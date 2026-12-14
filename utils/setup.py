"""Load local demo configuration; LangSmith is optional."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
SHELL_OVERRIDABLE = (
    "LABS_MODEL",
    "LABS_EMBEDDINGS",
    "LABS_JUDGE_MODEL",
    "LABS_VECTORSTORE",
    "OLLAMA_BASE_URL",
    "LABS_ALLOW_REMOTE_OLLAMA",
    "LABS_ALLOW_PROMPT_HUB",
    "LANGSMITH_TRACING",
)
LOCAL_MODEL = "ollama:qwen3.5:9b"
LOCAL_EMBEDDINGS = "ollama:qwen3-embedding:0.6b"


def ensure_local_runtime(*, tracing: bool | None = None) -> list[str]:
    """Use local Ollama in this process. Does not write .env. Hosted LABS_* specs are ignored."""
    pinned = []
    for key, default in (
        ("LABS_MODEL", LOCAL_MODEL),
        ("LABS_EMBEDDINGS", LOCAL_EMBEDDINGS),
        ("LABS_JUDGE_MODEL", LOCAL_MODEL),
    ):
        current = (os.getenv(key) or "").strip()
        if not current.startswith("ollama:"):
            os.environ[key] = default
            if current:
                pinned.append(key)
    os.environ.setdefault("LABS_VECTORSTORE", "chroma")
    os.environ.setdefault("OLLAMA_BASE_URL", "http://localhost:11434")
    if tracing is False:
        os.environ["LANGSMITH_TRACING"] = "false"
    return pinned


def load_env():
    exported = {k: os.environ[k] for k in SHELL_OVERRIDABLE if os.environ.get(k)}
    load_dotenv(ROOT / ".env", override=True)
    os.environ.update(exported)
    os.environ.setdefault("LANGSMITH_TRACING", "false")
    return ensure_local_runtime()


def quiet_known_warnings():
    import warnings

    warnings.filterwarnings(
        "ignore", message=r".*PydanticSerializationUnexpectedValue.*"
    )
    warnings.filterwarnings("ignore", message=r".*Pydantic serializer warnings.*")
    warnings.filterwarnings("ignore", category=UserWarning, module=r"pydantic.*")


def resolve_langsmith_project(*, tracing: bool) -> tuple[str | None, str]:
    """Return (workshop user or None, tracing project name). Always a usable project."""
    from utils.workshop import scoped, workshop_user

    user = None
    if (os.environ.get("WORKSHOP_USER") or "").strip():
        user = workshop_user()
    elif tracing or os.getenv("LANGSMITH_API_KEY"):
        # Notebooks and evals scope LangSmith names by WORKSHOP_USER.
        user = workshop_user()

    project = (os.getenv("LANGSMITH_PROJECT") or "").strip()
    if user:
        if "${WORKSHOP_USER}" in project:
            project = project.replace("${WORKSHOP_USER}", user)
        # Keep traces and evals on this attendee's project, never a shared default.
        if not project or user not in project:
            project = scoped("chart-qa")
        os.environ["LANGSMITH_PROJECT"] = project
    elif not project:
        project = "chart-qa"
    return user, project


def init_lab(*, require_langsmith=False, quiet=False):
    quiet_known_warnings()
    load_env()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from utils.models import embeddings_id, judge_model_id, model_id, ollama_base_url

    tracing = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    if require_langsmith and not os.getenv("LANGSMITH_API_KEY"):
        raise RuntimeError(
            "This optional operation needs LANGSMITH_API_KEY; local execution does not."
        )
    if tracing and not os.getenv("LANGSMITH_API_KEY"):
        raise RuntimeError(
            "Tracing is enabled but LANGSMITH_API_KEY is missing. Set LANGSMITH_TRACING=false."
        )
    user, project = resolve_langsmith_project(tracing=tracing)
    info = {
        "runtime": "local Ollama",
        "workshop_user": user or "(unset)",
        "langsmith_project": project,
        "tracing": "LangSmith opt-in" if tracing else "disabled (local)",
        "model": model_id(),
        "embeddings": embeddings_id(),
        "judge_model": judge_model_id(),
        "ollama_base_url": ollama_base_url(),
    }
    if not quiet:
        for k, v in info.items():
            print(f"{k:18s}: {v}")
    return info
