#!/usr/bin/env python
"""Windows 11 live smoke: install surface, Ollama, Chroma, one chart Q&A, Studio compile.

Not run by GitHub Actions. Ubuntu CI stays deterministic and does not start Ollama or Chroma.
A passing run is evidence only for this machine, these models, and this execution.

    windows_smoke.bat
    .venv\\Scripts\\python.exe scripts\\windows_smoke.py

Set SMOKE_ALLOW_OTHER_OS=1 to run the same checks on a non-Windows host.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import traceback
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS: list[tuple[str, str]] = []
QUESTION = "What dose of Thrombelix is documented for NH-1042?"
PATIENT = "NH-1042"
MEDICATION = "Thrombelix"
DOCUMENTED_DOSE = "2.5 mg"
STUDIO_URL = os.getenv("LANGGRAPH_STUDIO_URL", "http://127.0.0.1:2024")


def _pin_local_runtime() -> str:
    """Use local Ollama for this process. Do not write .env. Do not enable LangSmith."""
    from utils.setup import ensure_local_runtime, load_env, quiet_known_warnings

    quiet_known_warnings()
    pinned = load_env()
    ensure_local_runtime(tracing=False)
    if pinned:
        return (
            "process-local ollama: pin for "
            + ", ".join(pinned)
            + " (hosted .env specs are not used)"
        )
    return f"using {os.environ['LABS_MODEL']} / {os.environ['LABS_EMBEDDINGS']}"


def check(name: str, fn, *, warn: bool = False) -> None:
    try:
        detail = fn() or ""
        RESULTS.append((name, "PASS"))
        print(f"[PASS] {name:32s} {detail}", flush=True)
    except Exception as exc:  # noqa: BLE001
        status = "WARN" if warn else "FAIL"
        RESULTS.append((name, status))
        print(
            f"[{status}] {name:32s} {type(exc).__name__}: {str(exc).splitlines()[0][:180]}",
            flush=True,
        )
        if os.getenv("CHECK_SETUP_DEBUG"):
            traceback.print_exc()


def _answer_dict(answer) -> dict:
    if hasattr(answer, "model_dump"):
        return answer.model_dump()
    if isinstance(answer, dict):
        return answer
    return {}


def _citation_field(citation, field: str) -> str:
    if isinstance(citation, dict):
        return str(citation.get(field) or "")
    return str(getattr(citation, field, "") or "")


def _citation_source_text(citation) -> str:
    doc_id = _citation_field(citation, "doc_id").split("#", 1)[0]
    section = _citation_field(citation, "section")
    if "#" in _citation_field(citation, "doc_id"):
        section = _citation_field(citation, "doc_id").split("#", 1)[1] or section
    if doc_id.startswith("fhir/") or doc_id.endswith(".json"):
        from utils.corpus import load_fhir

        record = load_fhir(PATIENT)
        for value in record.values():
            if isinstance(value, dict) and str(value.get("id") or "") == section:
                return json.dumps(value)
            if isinstance(value, list):
                for row in value:
                    if isinstance(row, dict) and str(row.get("id") or "") == section:
                        return json.dumps(row)
        return ""
    from utils.corpus import documents_by_id

    doc = documents_by_id().get(doc_id)
    if doc is None or doc.patient_id != PATIENT:
        return ""
    return doc.body


_INLINE_SOURCE = re.compile(r"\[source:\s*([^\]#\s]+)(?:#([^\]]+))?\]", re.IGNORECASE)


def _citations_for_check(payload: dict) -> list:
    citations = list(payload.get("citations") or [])
    if citations:
        return citations
    parsed = []
    for match in _INLINE_SOURCE.finditer(payload.get("answer") or ""):
        parsed.append(
            {
                "doc_id": match.group(1).strip(),
                "section": (match.group(2) or "").strip(),
                "quote": "",
            }
        )
    return parsed


def assert_patient_medication_answer(payload: dict) -> None:
    """Require a grounded Thrombelix dose answer from this patient's chart."""
    text = (payload.get("answer") or "").strip()
    citations = _citations_for_check(payload)
    if MEDICATION.lower() not in text.lower():
        raise RuntimeError(f"answer did not mention {MEDICATION}: {text[:120]!r}")
    if DOCUMENTED_DOSE.lower() not in text.lower():
        raise RuntimeError(
            f"answer did not mention the documented {MEDICATION} dose {DOCUMENTED_DOSE}: {text[:120]!r}"
        )
    matching = []
    for citation in citations:
        doc_id = _citation_field(citation, "doc_id")
        if PATIENT not in doc_id:
            continue
        source = (
            f"{_citation_field(citation, 'quote')}\n{_citation_source_text(citation)}"
        )
        if (
            MEDICATION.lower() in source.lower()
            and DOCUMENTED_DOSE.lower() in source.lower()
        ):
            matching.append(citation)
    if not matching:
        ids = [_citation_field(citation, "doc_id") for citation in citations]
        quotes = [_citation_field(citation, "quote") for citation in citations]
        raise RuntimeError(
            f"expected a {PATIENT} citation whose source mentions {MEDICATION} {DOCUMENTED_DOSE}; "
            f"citations={ids}; quotes={quotes}"
        )


def main() -> int:
    print("Windows 11 live smoke (Ollama + Chroma + one chart Q&A)\n", flush=True)
    print(
        "Ubuntu CI does not run this. It does not prove production readiness.\n",
        flush=True,
    )

    def platform_ok():
        if sys.platform != "win32" and os.getenv(
            "SMOKE_ALLOW_OTHER_OS", ""
        ).strip().lower() not in {
            "1",
            "true",
            "yes",
        }:
            raise RuntimeError(
                f"platform is {sys.platform}; this procedure is for Windows 11 "
                "(set SMOKE_ALLOW_OTHER_OS=1 to override)"
            )
        return sys.platform

    check("Windows host", platform_ok)

    def venv_python():
        return str(Path(sys.executable))

    check("Python interpreter", venv_python)
    check("Local Ollama runtime pin", _pin_local_runtime)

    def setup_check():
        env = os.environ.copy()
        env["LANGSMITH_TRACING"] = "false"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_setup.py")],
            cwd=str(ROOT),
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                "scripts/check_setup.py reported failures (Python, Ollama, models, or embeddings)"
            )
        return "check_setup passed"

    check("Install / Ollama / embeddings", setup_check)

    def chroma_index_and_retrieve():
        from chart_qa_graph import RAG_CONFIG
        from utils.retrieval import CHROMA_DIR, build_vectorstore, retrieve

        store = build_vectorstore(RAG_CONFIG, verbose=True)
        if type(store).__name__ != "Chroma":
            raise RuntimeError(
                f"expected persistent Chroma, got {type(store).__name__} (check chromadb / langchain-chroma)"
            )
        if not CHROMA_DIR.exists():
            raise RuntimeError(f"{CHROMA_DIR} was not created")
        count = store._collection.count()
        if count < 1:
            raise RuntimeError("Chroma collection is empty after index")
        docs = retrieve("Thrombelix dose", PATIENT, RAG_CONFIG)
        if not docs:
            raise RuntimeError("retrieve() returned no passages for NH-1042 Thrombelix")
        doc_ids = {d.metadata.get("doc_id") for d in docs}
        if not any(str(i).startswith(PATIENT) for i in doc_ids):
            raise RuntimeError(f"retrieved doc_ids {doc_ids} do not include {PATIENT}")
        reused = build_vectorstore(RAG_CONFIG, verbose=True)
        if type(reused).__name__ != "Chroma":
            raise RuntimeError("second build_vectorstore() did not return Chroma")
        return f"{count} chunks on disk; retrieve {len(docs)} hits; collection reused"

    check("Chroma index + retrieval", chroma_index_and_retrieve)

    def live_rag_answer():
        from chart_qa_graph import rag_answer

        out = rag_answer(QUESTION, PATIENT)
        payload = _answer_dict(out.get("answer"))
        text = (payload.get("answer") or "").strip()
        citations = _citations_for_check(payload)
        if not text:
            raise RuntimeError("rag_answer returned an empty answer")
        assert_patient_medication_answer(payload)
        return (
            f"{payload.get('disposition')}; {len(citations)} citation(s); {text[:80]!r}"
        )

    check("Live answers + citations", live_rag_answer)

    def live_chart_qa_workflow():
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.types import Command

        from chart_qa_graph import build_workflow

        graph = build_workflow(checkpointer=InMemorySaver())
        cfg = {"configurable": {"thread_id": str(uuid.uuid4()), "patient_id": PATIENT}}
        state = graph.invoke({"question": QUESTION, "patient_id": PATIENT}, cfg)
        if state.get("__interrupt__"):
            state = graph.invoke(
                Command(resume={"type": "reject", "message": "smoke auto-reject"}), cfg
            )
            raise RuntimeError(
                "workflow paused at human_review for a factual dose question; "
                f"path={state.get('path')}"
            )
        payload = _answer_dict(state.get("answer"))
        text = (payload.get("answer") or "").strip()
        citations = payload.get("citations") or []
        path = state.get("path") or []
        if "mask_phi" not in path:
            raise RuntimeError(f"path {path} did not start at mask_phi")
        if not text:
            raise RuntimeError(f"workflow returned an empty answer; path={path}")
        if payload.get("disposition") not in {"answered", "not_in_record"}:
            raise RuntimeError(
                f"unexpected disposition {payload.get('disposition')!r}; path={path}; {text[:120]!r}"
            )
        assert_patient_medication_answer(payload)
        return f"path={' -> '.join(path)}; disposition={payload.get('disposition')}; {len(citations)} citation(s)"

    check("Live chart-Q&A workflow", live_chart_qa_workflow)

    def studio_graphs():
        from chart_qa_graph import STUDIO_GRAPH_EXPORTS, compile_studio_graphs

        cfg = json.loads((ROOT / "langgraph.json").read_text(encoding="utf-8"))[
            "graphs"
        ]
        graphs = compile_studio_graphs()
        missing = [
            name
            for name, attr in STUDIO_GRAPH_EXPORTS.items()
            if attr not in graphs or not hasattr(graphs[attr], "invoke")
        ]
        if missing:
            raise RuntimeError(f"Studio graphs failed to compile: {missing}")
        if set(cfg) != set(STUDIO_GRAPH_EXPORTS):
            raise RuntimeError("langgraph.json keys do not match STUDIO_GRAPH_EXPORTS")
        return ", ".join(sorted(cfg))

    check("LangGraph Studio graphs compile", studio_graphs)

    def studio_cli():
        import langgraph_cli  # noqa: F401

        return f"CLI importable. Manual: uv run langgraph dev  then open {STUDIO_URL} and select chart_qa_workflow"

    check("LangGraph Studio CLI", studio_cli, warn=True)

    def studio_server():
        url = STUDIO_URL.rstrip("/") + "/ok"
        with urllib.request.urlopen(url, timeout=2) as response:
            response.read(64)
        return f"{STUDIO_URL} responding"

    check("LangGraph Studio server", studio_server, warn=True)

    failures = [x for x in RESULTS if x[1] == "FAIL"]
    warns = [x for x in RESULTS if x[1] == "WARN"]
    passed = len(RESULTS) - len(failures) - len(warns)
    print(
        f"\n{passed} passed, {len(warns)} warn, {len(failures)} fail ({len(RESULTS)} checks).",
        flush=True,
    )
    print(
        "Studio UI is not started by this script. After PASS, run: uv run langgraph dev",
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
