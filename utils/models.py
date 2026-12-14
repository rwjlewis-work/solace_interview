"""Local-only model configuration. Hosted providers are rejected."""

from __future__ import annotations

import os
from urllib.parse import urlparse

from langchain.chat_models import init_chat_model

DEFAULT_MODEL = "ollama:qwen3.5:9b"
DEFAULT_EMBEDDINGS = "ollama:qwen3-embedding:0.6b"
DEFAULT_JUDGE_MODEL = DEFAULT_MODEL
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
# Ollama's runtime default is far smaller than Qwen 3.5's trained window. Agent loops that
# keep retrieved passages in the prompt otherwise stop with done_reason=length.
DEFAULT_NUM_CTX = 16384
# Structured JSON and judges must finish inside the context window. Uncapped Qwen thinking
# can fill all 16384 tokens and return text the JSON parser cannot read.
DEFAULT_STRUCTURED_NUM_PREDICT = 4096
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
_OPT_IN_TRUE = {"1", "true", "yes", "on"}


def _local_spec(value: str, setting: str) -> str:
    spec = (value or "").strip()
    if not spec.startswith("ollama:") or not spec.split(":", 1)[1]:
        raise ValueError(
            f"{setting} must be ollama:model-name (e.g. ollama:qwen3.5:9b); hosted providers are disabled. "
            "Use the values in .env.example, or run setup_windows.bat / run_local.bat."
        )
    return spec


def model_id() -> str:
    return _local_spec(os.getenv("LABS_MODEL", DEFAULT_MODEL), "LABS_MODEL")


def embeddings_id() -> str:
    return _local_spec(
        os.getenv("LABS_EMBEDDINGS", DEFAULT_EMBEDDINGS), "LABS_EMBEDDINGS"
    )


def judge_model_id() -> str:
    return _local_spec(
        os.getenv("LABS_JUDGE_MODEL", DEFAULT_JUDGE_MODEL), "LABS_JUDGE_MODEL"
    )


def allow_remote_ollama() -> bool:
    """Remote Ollama is off unless the operator sets LABS_ALLOW_REMOTE_OLLAMA."""
    raw = (os.getenv("LABS_ALLOW_REMOTE_OLLAMA") or "0").strip().lower()
    return raw in _OPT_IN_TRUE


def ollama_base_url() -> str:
    """Ollama endpoint. Loopback is the default; remote hosts need an explicit opt-in."""
    raw = (os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")
    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or not host:
        raise ValueError(
            "OLLAMA_BASE_URL must be an http(s) Ollama endpoint with a host; "
            f"got {raw!r}."
        )
    if host in _LOOPBACK_HOSTS:
        return raw
    if allow_remote_ollama():
        return raw
    raise ValueError(
        "OLLAMA_BASE_URL must be a loopback Ollama endpoint "
        f"(localhost, 127.0.0.1, or ::1); got {raw!r}. "
        "Set LABS_ALLOW_REMOTE_OLLAMA=1 to opt in to a remote Ollama server."
    )


def get_model(spec: str | None = None, **kwargs):
    kwargs.setdefault("temperature", 0)
    kwargs.setdefault("num_ctx", DEFAULT_NUM_CTX)
    return init_chat_model(
        _local_spec(spec or model_id(), "model"),
        base_url=ollama_base_url(),
        **kwargs,
    )


def get_structured_model(spec: str | None = None, **kwargs):
    """Chat model for schema-constrained JSON (`with_structured_output`).

    Qwen 3.5 thinking is left on for ordinary chat and tool loops. Structured calls
    need the JSON object in `message.content`, so thinking stays off unless the
    caller overrides `reasoning`.
    """
    kwargs.setdefault("reasoning", False)
    kwargs.setdefault("num_predict", DEFAULT_STRUCTURED_NUM_PREDICT)
    return get_model(spec, **kwargs)


def get_judge_model(**kwargs):
    kwargs.setdefault("reasoning", False)
    kwargs.setdefault("num_predict", DEFAULT_STRUCTURED_NUM_PREDICT)
    return get_model(judge_model_id(), **kwargs)


def get_embeddings(spec: str | None = None):
    from langchain.embeddings import init_embeddings

    return init_embeddings(
        _local_spec(spec or embeddings_id(), "embeddings"),
        base_url=ollama_base_url(),
    )
