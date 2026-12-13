"""Local-only model configuration. Hosted providers are rejected."""
from __future__ import annotations
import os
from langchain.chat_models import init_chat_model
DEFAULT_MODEL="ollama:qwen3.5:9b"
DEFAULT_EMBEDDINGS="ollama:qwen3-embedding:0.6b"
DEFAULT_JUDGE_MODEL=DEFAULT_MODEL
def _local_spec(value: str, setting: str) -> str:
    spec=(value or "").strip()
    if not spec.startswith("ollama:") or not spec.split(":",1)[1]:
        raise ValueError(
            f"{setting} must be ollama:model-name (e.g. ollama:qwen3.5:9b); hosted providers are disabled. "
            "Use the values in .env.example, or run setup_windows.bat / run_local.bat."
        )
    return spec
def model_id() -> str: return _local_spec(os.getenv("LABS_MODEL",DEFAULT_MODEL),"LABS_MODEL")
def embeddings_id() -> str: return _local_spec(os.getenv("LABS_EMBEDDINGS",DEFAULT_EMBEDDINGS),"LABS_EMBEDDINGS")
def judge_model_id() -> str: return _local_spec(os.getenv("LABS_JUDGE_MODEL",DEFAULT_JUDGE_MODEL),"LABS_JUDGE_MODEL")
def _url() -> str: return os.getenv("OLLAMA_BASE_URL","http://localhost:11434").rstrip("/")
def get_model(spec: str|None=None, **kwargs):
    return init_chat_model(_local_spec(spec or model_id(),"model"),base_url=_url(),temperature=0,**kwargs)
def get_judge_model(**kwargs): return get_model(judge_model_id(),**kwargs)
def get_embeddings(spec: str|None=None):
    from langchain.embeddings import init_embeddings
    return init_embeddings(_local_spec(spec or embeddings_id(),"embeddings"),base_url=_url())
