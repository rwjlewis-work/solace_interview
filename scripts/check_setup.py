#!/usr/bin/env python
"""Verify local Python, Ollama, models, inference, embeddings and Chroma."""

from __future__ import annotations

import json
import os
import sys
import traceback
import urllib.request
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULTS: list[tuple[str, str]] = []


def check(name: str, fn: Callable[[], str | None], warn: bool = False) -> None:
    try:
        detail = fn() or ""
        RESULTS.append((name, "PASS"))
        print(f"[PASS] {name:24s} {detail}")
    except Exception as exc:
        status = "WARN" if warn else "FAIL"
        RESULTS.append((name, status))
        print(
            f"[{status}] {name:24s} {type(exc).__name__}: {str(exc).splitlines()[0][:140]}"
        )
        if os.getenv("CHECK_SETUP_DEBUG"):
            traceback.print_exc()


def main() -> int:
    print("Local chart Q&A setup check\n")

    def py() -> str:
        version = sys.version_info
        if (version.major, version.minor) != (3, 11):
            raise RuntimeError(
                f"Python {version.major}.{version.minor}; project requires 3.11"
            )
        return f"{version.major}.{version.minor}.{version.micro}"

    check("Python 3.11", py)

    def env() -> str:
        from utils.setup import load_env

        pinned = load_env()
        loc = (
            ".env loaded"
            if (ROOT / ".env").exists()
            else ".env absent; defaults active"
        )
        if pinned:
            return (
                loc
                + "; process-local ollama: pin for "
                + ", ".join(pinned)
                + " (hosted .env specs are not used)"
            )
        return loc

    check("Environment", env)

    from utils.models import (
        embeddings_id,
        get_embeddings,
        get_model,
        model_id,
        ollama_base_url,
    )

    def ollama() -> str:
        url = ollama_base_url() + "/api/tags"
        with urllib.request.urlopen(url, timeout=5) as response:
            names = [model["name"] for model in json.load(response).get("models", [])]
        specs = (model_id(), embeddings_id())
        missing = [
            spec.split(":", 1)[1]
            for spec in specs
            if not any(
                name == spec.split(":", 1)[1]
                or name.startswith(spec.split(":", 1)[1] + ":")
                for name in names
            )
        ]
        if missing:
            raise RuntimeError("Missing model(s): " + ", ".join(missing))
        return "Ollama reachable; configured models present"

    check("Ollama + models", ollama)
    check(
        "Local chat inference",
        lambda: str(get_model().invoke("Reply READY").content)[:60],
    )
    check(
        "Local embeddings",
        lambda: f"dimension {len(get_embeddings().embed_query('chart record'))}",
    )

    def chroma() -> str:
        import chromadb
        from langchain_chroma import Chroma

        _ = (chromadb, Chroma)
        return "Chroma available; persistent index in .chroma/"

    check("Local vector store", chroma, True)
    failures = [item for item in RESULTS if item[1] == "FAIL"]
    print(f"\n{len(RESULTS) - len(failures)}/{len(RESULTS)} checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
