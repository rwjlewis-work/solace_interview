"""Chunking, a local persistent vector store, and a patient-filtered retriever for the chart corpus.

Every retrieval fix (see `notebooks/optional/improve_retrieval.ipynb`) is a field on `RetrievalConfig`, so a single object describes a pipeline variant:

| Field              | naive baseline | What the fix does                                                  |
|--------------------|----------------|--------------------------------------------------------------------|
| `chunker`          | "naive"        | "structure": split on sections, keep tables whole, add a header    |
| `chunk_size`       | 500            | bigger chunks keep addenda with their context                      |
| `chunk_overlap`    | 0              | overlap stops a key sentence from being cut off its subject        |
| `date_aware`       | False          | over-fetch candidates, recency-rank them, then show dates newest first |
| `query_rewrite`    | False          | rewrite the question into clinical shorthand (SOB, c/o, NC…)       |
| `bind_patient`     | False          | always filter on the session's patient ID, never the model's guess |

Vector store: Chroma persisted to `.chroma/` (one collection per chunking config, embeddings
model, and fingerprint of the retrievable chart files). Editing a chart without changing the
chunk count still produces a new collection instead of reusing stale vectors. After the current
collection is built successfully, obsolete `chart-*` collections from earlier fingerprints are
deleted. Force a rebuild with `build_vectorstore(..., rebuild=True)` or by deleting `.chroma/`.
A rebuild indexes a replacement collection and switches to it only after indexing succeeds, so an
in-flight query can still search the previous collection.
If a chart file is replaced while keeping the same size and timestamp, call
`invalidate_corpus_cache()` or rebuild so the fingerprint cache re-reads file contents.
If Chroma can't be imported or started, it falls back to LangChain's `InMemoryVectorStore`
automatically, so the lab still runs. That fallback is not cached, so a later call retries Chroma.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import threading
import time
import warnings
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, cast

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.corpus import (
    CHARTS_DIR,
    EXCLUDED_FROM_RETRIEVAL,
    ROOT,
    ChartDoc,
    load_documents,
    slugify,
)
from utils.models import embeddings_id, get_embeddings, get_model
from utils.phi import mask_documents, mask_text

CHROMA_DIR = ROOT / ".chroma"


@dataclass(frozen=True)
class RetrievalConfig:
    name: str = "baseline"
    chunker: str = "naive"  # "naive" | "structure"
    chunk_size: int = 500
    chunk_overlap: int = 0
    k: int = 4
    date_aware: bool = False
    query_rewrite: bool = False
    bind_patient: bool = False

    def chunk_key(self) -> str:
        return f"{self.chunker}-{self.chunk_size}-{self.chunk_overlap}"

    def with_(self, **changes) -> "RetrievalConfig":
        return replace(self, **changes)


# Date-aware retrieval must not date-sort only the first `k` nearest neighbors: a newer relevant
# note can rank just outside that cutoff. Over-fetch a larger relevance pool, keep the newest
# candidates from that pool, fill remaining slots by similarity, then present newest first.
_DATE_AWARE_OVERFETCH_FACTOR = 8
_DATE_AWARE_MIN_CANDIDATES = 32


BASELINE = RetrievalConfig()
# v1: structure-aware chunking (tables stay whole) + date-aware ranking + session-bound patient filter.
IMPROVED_V1 = RetrievalConfig(
    name="improved-v1",
    chunker="structure",
    chunk_size=800,
    chunk_overlap=0,
    k=5,
    date_aware=True,
    bind_patient=True,
)
# v2: v1 + abbreviation-aware query rewriting + bigger chunks with overlap (addenda keep their context).
IMPROVED_V2 = IMPROVED_V1.with_(
    name="improved-v2", chunk_size=2400, chunk_overlap=300, k=6, query_rewrite=True
)
CONFIGS = {c.name: c for c in (BASELINE, IMPROVED_V1, IMPROVED_V2)}


# --------------------------------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------------------------------


def _section_at(doc: ChartDoc, offset: int) -> str:
    """Anchor of the `## ` section that contains character `offset` of the body."""
    anchor = "header"
    for m in re.finditer(r"(?m)^## (.+)$", doc.body):
        if m.start() > offset:
            break
        anchor = slugify(m.group(1))
    return anchor


def naive_chunks(docs, chunk_size: int = 500, chunk_overlap: int = 0) -> list[Document]:
    """Lab 1 default: fixed-size character chunks over the raw body. No awareness of tables or sections,
    and the chunk text carries no date or document context."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        add_start_index=True,
    )
    out = []
    for doc in docs:
        for i, piece in enumerate(
            splitter.create_documents([doc.body], metadatas=[doc.metadata()])
        ):
            start = piece.metadata.pop("start_index", 0)
            piece.metadata.update(
                {"section": _section_at(doc, max(start, 0)), "chunk": i}
            )
            out.append(piece)
    return out


def _blocks(text: str) -> list[str]:
    """Split a section into paragraphs, keeping every Markdown table as ONE atomic block."""
    blocks: list[str] = []
    buf: list[str] = []
    in_table = False
    for line in text.splitlines():
        is_table = line.lstrip().startswith("|")
        if is_table != in_table and buf:
            blocks.append("\n".join(buf).strip())
            buf = []
        in_table = is_table
        if not is_table and not line.strip():
            if buf:
                blocks.append("\n".join(buf).strip())
                buf = []
            continue
        buf.append(line)
    if buf:
        blocks.append("\n".join(buf).strip())
    return [b for b in blocks if b]


def structure_chunks(
    docs, chunk_size: int = 800, chunk_overlap: int = 0
) -> list[Document]:
    """Section-aware chunking. Each chunk:
    - stays inside one `## ` section,
    - never splits a Markdown table (a table is atomic, even if longer than `chunk_size`),
    - starts with a context header: title | doc type | date | section.
    """
    fallback = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    out = []
    for doc in docs:
        n = 0
        for sec in doc.sections:
            header = (
                f"[{doc.title} | {doc.doc_type} | {doc.date} | section: {sec.heading}]"
            )
            pieces: list[str] = []
            current = ""
            for block in _blocks(sec.text):
                if block.startswith("|"):
                    if current:
                        pieces.append(current)
                        current = ""
                    pieces.append(block)
                    continue
                if len(current) + len(block) + 2 <= chunk_size:
                    current = f"{current}\n\n{block}" if current else block
                    continue
                if current:
                    pieces.append(current)
                if len(block) > chunk_size:
                    pieces.extend(fallback.split_text(block))
                    current = ""
                else:
                    tail = current[-chunk_overlap:] if chunk_overlap and current else ""
                    candidate = f"{tail}\n\n{block}".strip() if tail else block
                    current = candidate if len(candidate) <= chunk_size else block
            if current:
                pieces.append(current)
            for piece in pieces:
                meta = {**doc.metadata(), "section": sec.anchor, "chunk": n}
                out.append(Document(page_content=f"{header}\n{piece}", metadata=meta))
                n += 1
    return out


def chunk_corpus(config: RetrievalConfig = BASELINE, docs=None) -> list[Document]:
    docs = list(docs or load_documents())
    if config.chunker == "structure":
        return structure_chunks(docs, config.chunk_size, config.chunk_overlap)
    return naive_chunks(docs, config.chunk_size, config.chunk_overlap)


# --------------------------------------------------------------------------------------------------
# Vector store (Chroma, persistent) with in-memory fallback
# --------------------------------------------------------------------------------------------------

_STORES: dict[str, object] = {}
_BUILD_LOCK = (
    threading.Lock()
)  # agents call tools in parallel threads; build/open each index exactly once
_FP_CACHE: dict[str, str] = {}  # cheap file-stat key -> content fingerprint
_LIVE_COLLECTIONS: dict[str, str] = {}  # logical collection key -> live physical name
_PREVIOUS_COLLECTIONS: dict[str, str] = {}  # logical key -> previous physical name
_LIVE_MAP_DIR: Path | None = None
_REBUILD_MARK = "--rebuild-"


def _retrievable_chart_paths() -> list:
    return sorted(
        p for p in CHARTS_DIR.glob("*/*.md") if p.name not in EXCLUDED_FROM_RETRIEVAL
    )


def _corpus_stat_key() -> str:
    """Cheap corpus identity from path, mtime, and size. Avoids re-reading files on cache hits."""
    hasher = hashlib.sha1()
    paths = _retrievable_chart_paths()
    hasher.update(str(len(paths)).encode())
    for path in paths:
        stat = path.stat()
        hasher.update(path.relative_to(CHARTS_DIR).as_posix().encode())
        hasher.update(b"\0")
        hasher.update(str(stat.st_mtime_ns).encode())
        hasher.update(b"\0")
        hasher.update(str(stat.st_size).encode())
        hasher.update(b"\0")
    return hasher.hexdigest()


def _corpus_fingerprint() -> str:
    """Hash retrievable chart files. Changes when identity or contents change, even if chunk count does not."""
    stat_key = _corpus_stat_key()
    cached = _FP_CACHE.get(stat_key)
    if cached:
        return cached
    hasher = hashlib.sha1()
    paths = _retrievable_chart_paths()
    hasher.update(str(len(paths)).encode())
    for path in paths:
        hasher.update(path.relative_to(CHARTS_DIR).as_posix().encode())
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    fingerprint = hasher.hexdigest()[:12]
    _FP_CACHE.clear()
    _FP_CACHE[stat_key] = fingerprint
    return fingerprint


def invalidate_corpus_cache() -> None:
    """Drop cached corpus identity and in-process stores after chart files are replaced.

    `_FP_CACHE` is keyed by path, modification time, and size. A replacement that preserves
    size and timestamp would otherwise reuse the previous content fingerprint and keep a
    stale vector collection. Call this, or `build_vectorstore(..., rebuild=True)`, after
    such a replacement.
    """
    _invalidate_fingerprint_cache()
    _STORES.clear()


def _invalidate_fingerprint_cache() -> None:
    """Re-read chart identity without dropping the live in-process stores."""
    _FP_CACHE.clear()
    load_documents.cache_clear()


_WINDOWS_LOCK_CONTENTION_ERRNOS = frozenset({errno.EACCES, errno.EAGAIN, errno.EDEADLK})
_WINDOWS_LOCK_CONTENTION_WINERRORS = frozenset({32, 33})  # sharing / lock violation
_CHROMA_LOCK_RETRY_S = 0.05


def _chroma_lock_timeout_s() -> float:
    raw = os.getenv("LABS_CHROMA_LOCK_TIMEOUT", "30")
    try:
        timeout = float(raw)
    except ValueError as exc:
        raise ValueError(
            "LABS_CHROMA_LOCK_TIMEOUT must be a number of seconds"
        ) from exc
    if timeout < 0:
        raise ValueError("LABS_CHROMA_LOCK_TIMEOUT must be >= 0")
    return timeout


def _is_windows_lock_contention(exc: OSError) -> bool:
    if exc.errno in _WINDOWS_LOCK_CONTENTION_ERRNOS:
        return True
    return getattr(exc, "winerror", None) in _WINDOWS_LOCK_CONTENTION_WINERRORS


def _windows_msvcrt() -> Any:
    """Import msvcrt behind Any so Ubuntu type checkers can see Windows lock APIs.

    typeshed exposes `locking` / `LK_*` only when `sys.platform == "win32"`.
    """
    import msvcrt

    return cast(Any, msvcrt)


def _acquire_windows_chroma_lock(handle, lock_path: Path) -> None:
    msvcrt = _windows_msvcrt()

    timeout = _chroma_lock_timeout_s()
    deadline = time.monotonic() + timeout
    while True:
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            return
        except OSError as exc:
            if not _is_windows_lock_contention(exc):
                raise
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Could not acquire Chroma build lock {lock_path} within {timeout:g}s"
                ) from exc
            time.sleep(_CHROMA_LOCK_RETRY_S)


@contextmanager
def _chroma_build_lock():
    """Serialize collection init/rebuild across processes that share `.chroma/`."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    lock_path = CHROMA_DIR / ".build.lock"
    handle = open(lock_path, "a+b")
    acquired = False
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            _acquire_windows_chroma_lock(handle, lock_path)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        acquired = True
        yield
    finally:
        try:
            if acquired:
                handle.seek(0)
                if os.name == "nt":
                    msvcrt = _windows_msvcrt()
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def _collection_name(config: RetrievalConfig) -> str:
    digest = hashlib.sha1(
        f"{config.chunk_key()}|{embeddings_id()}|{_corpus_fingerprint()}".encode()
    ).hexdigest()[:10]
    return f"chart-{config.chunk_key()}-{digest}"


def _live_map_path() -> Path:
    return CHROMA_DIR / "live_collections.json"


def _hydrate_live_maps() -> None:
    """Load the persisted live/previous collection names for the current `.chroma/` directory."""
    global _LIVE_MAP_DIR
    if _LIVE_MAP_DIR == CHROMA_DIR:
        return
    _LIVE_COLLECTIONS.clear()
    _PREVIOUS_COLLECTIONS.clear()
    _LIVE_MAP_DIR = CHROMA_DIR
    path = _live_map_path()
    if not path.exists():
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(payload, dict):
        return
    live = payload.get("live", payload)
    previous = payload.get("previous", {})
    if isinstance(live, dict):
        _LIVE_COLLECTIONS.update(
            {str(key): str(value) for key, value in live.items() if value}
        )
    if isinstance(previous, dict):
        _PREVIOUS_COLLECTIONS.update(
            {str(key): str(value) for key, value in previous.items() if value}
        )


def _save_live_maps() -> None:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    path = _live_map_path()
    tmp = path.with_suffix(".json.tmp")
    payload = {
        "live": dict(sorted(_LIVE_COLLECTIONS.items())),
        "previous": dict(sorted(_PREVIOUS_COLLECTIONS.items())),
    }
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _physical_collection_name(logical_key: str) -> str:
    _hydrate_live_maps()
    return _LIVE_COLLECTIONS.get(logical_key, logical_key)


def _rebuild_generation(name: str) -> int:
    if _REBUILD_MARK not in name:
        return 0
    suffix = name.rsplit(_REBUILD_MARK, 1)[-1]
    return int(suffix) if suffix.isdigit() else 0


def _next_rebuild_collection_name(logical_key: str) -> str:
    current = _physical_collection_name(logical_key)
    previous = _PREVIOUS_COLLECTIONS.get(logical_key, "")
    generation = max(_rebuild_generation(current), _rebuild_generation(previous), 0) + 1
    return f"{logical_key}{_REBUILD_MARK}{generation}"


def _publish_live_collection(logical_key: str, physical_name: str) -> None:
    _hydrate_live_maps()
    previous = _physical_collection_name(logical_key)
    if previous != physical_name:
        _PREVIOUS_COLLECTIONS[logical_key] = previous
    _LIVE_COLLECTIONS[logical_key] = physical_name
    _save_live_maps()


def _retained_collection_names(config: RetrievalConfig, current_key: str) -> set[str]:
    """Collections that belong to the current corpus fingerprint.

    Keep the collection just built, plus the current-fingerprint collection for every named
    config. Custom configs stay only while they are the collection being built. The previous
    physical collection for a rebuilt key stays until a later rebuild replaces that generation.
    """
    _hydrate_live_maps()
    names = {current_key, _physical_collection_name(current_key)}
    names.update(_collection_name(cfg) for cfg in CONFIGS.values())
    names.update(_LIVE_COLLECTIONS.values())
    names.update(_PREVIOUS_COLLECTIONS.values())
    previous = _PREVIOUS_COLLECTIONS.get(current_key)
    if previous:
        names.add(previous)
    return names


def _listed_collection_names(client) -> list[str]:
    listed = client.list_collections() or []
    names = []
    for item in listed:
        if isinstance(item, str):
            names.append(item)
        else:
            names.append(str(getattr(item, "name", item)))
    return names


def _prune_obsolete_chroma_collections(store, keep: set[str]) -> None:
    """Delete persistent `chart-*` collections that are not in `keep`.

    Call only after the current collection exists with the expected chunk count, so a failed
    rebuild cannot remove the last usable index.
    """
    client = getattr(store, "_client", None)
    if client is None:
        return
    try:
        names = _listed_collection_names(client)
    except Exception as exc:  # noqa: BLE001  # prune is best-effort; keep serving the current store
        warnings.warn(
            f"Could not list Chroma collections for retention ({type(exc).__name__}: {exc})."
        )
        return
    for name in names:
        if not name.startswith("chart-") or name in keep:
            continue
        try:
            client.delete_collection(name)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"Could not delete obsolete Chroma collection {name} ({type(exc).__name__}: {exc})."
            )
    for stale_key in [key for key in _STORES if key not in keep]:
        _STORES.pop(stale_key, None)


def build_vectorstore(
    config: RetrievalConfig = BASELINE, *, rebuild: bool = False, verbose: bool = True
):
    """Return a vector store for `config`'s chunking.

    Collections are identified by chunking config, embeddings model, and a fingerprint of the
    retrievable chart files. A document edit that leaves the chunk count unchanged still
    invalidates both the persisted Chroma collection and the in-process `_STORES` cache.
    After the current collection is confirmed, obsolete persistent `chart-*` collections from
    earlier fingerprints are deleted.

    Pass `rebuild=True` to re-index the current collection (same sources, same config).
    Rebuild re-hashes chart files first so a timestamp-preserving file replacement is seen
    before the collection name is chosen. The live collection stays searchable until the
    replacement index is complete; then the process cache switches to the new collection.
    Delete `.chroma/` to drop all persisted indexes. Thread-safe and process-safe for a
    shared `.chroma/` directory.
    """
    if rebuild:
        _invalidate_fingerprint_cache()
    key = _collection_name(config)
    if key in _STORES and not rebuild:
        return _STORES[key]
    with _BUILD_LOCK:
        if key in _STORES and not rebuild:
            return _STORES[key]
        prefix = f"chart-{config.chunk_key()}-"
        if not rebuild:
            for stale_key in [k for k in _STORES if k.startswith(prefix) and k != key]:
                _STORES.pop(stale_key, None)
        with _chroma_build_lock():
            store = _build_vectorstore(config, key, rebuild=rebuild, verbose=verbose)
        if rebuild:
            for stale_key in [k for k in _STORES if k.startswith(prefix) and k != key]:
                _STORES.pop(stale_key, None)
            if type(store).__name__ == "Chroma":
                _STORES[key] = store
        return store


def _build_vectorstore(
    config: RetrievalConfig, key: str, *, rebuild: bool, verbose: bool
):
    embeddings = get_embeddings()
    load_documents.cache_clear()  # fingerprint is from disk; do not chunk a stale LRU snapshot
    chunks = chunk_corpus(config)
    ids = [f"{c.metadata['doc_id']}::{c.metadata['chunk']}" for c in chunks]
    store = None
    chroma_cls = None
    if os.getenv("LABS_VECTORSTORE", "chroma").lower() == "chroma":
        try:
            from langchain_chroma import Chroma

            chroma_cls = Chroma

            def _open(collection_name: str):
                return Chroma(
                    collection_name=collection_name,
                    embedding_function=embeddings,
                    persist_directory=str(CHROMA_DIR),
                    collection_metadata={"hnsw:space": "cosine"},
                )

            live_name = _physical_collection_name(key)
            live_store = _open(live_name)
            live_count = live_store._collection.count()
            if rebuild and live_count:
                staging_name = _next_rebuild_collection_name(key)
                store = _open(staging_name)
                if store._collection.count():
                    store.reset_collection()
                for i in range(0, len(chunks), 128):
                    store.add_documents(chunks[i : i + 128], ids=ids[i : i + 128])
                if store._collection.count() != len(chunks):
                    raise RuntimeError(
                        f"Chroma rebuild indexed {store._collection.count()} of {len(chunks)} chunks"
                    )
                _publish_live_collection(key, staging_name)
                if verbose:
                    print(
                        f"Chroma: indexed {len(chunks)} chunks → .chroma/{staging_name}"
                    )
            else:
                store = live_store
                if rebuild:
                    store.reset_collection()
                existing = store._collection.count()
                if existing != len(chunks):
                    if existing:
                        store.reset_collection()
                    for i in range(0, len(chunks), 128):
                        store.add_documents(chunks[i : i + 128], ids=ids[i : i + 128])
                    if verbose:
                        print(
                            f"Chroma: indexed {len(chunks)} chunks → .chroma/{live_name}"
                        )
                elif verbose:
                    print(f"Chroma: reusing {existing} chunks from .chroma/{live_name}")
            if store._collection.count() == len(chunks):
                _prune_obsolete_chroma_collections(
                    store, _retained_collection_names(config, key)
                )
        except Exception as exc:  # noqa: BLE001  # any Chroma problem → fall back, keep the lab running
            store = None
            if rebuild and chroma_cls is not None:
                try:
                    restored = chroma_cls(
                        collection_name=_physical_collection_name(key),
                        embedding_function=embeddings,
                        persist_directory=str(CHROMA_DIR),
                        collection_metadata={"hnsw:space": "cosine"},
                    )
                    if restored._collection.count() == len(chunks):
                        store = restored
                except Exception:  # noqa: BLE001  # keep the original fallback path
                    store = None
            if store is None and rebuild and key in _STORES:
                warnings.warn(
                    f"Chroma rebuild failed ({type(exc).__name__}: {exc}); keeping the previous collection."
                )
                return _STORES[key]
            if store is None:
                warnings.warn(
                    f"Chroma unavailable ({type(exc).__name__}: {exc}); using InMemoryVectorStore."
                )
    if store is None:
        from langchain_core.vectorstores import InMemoryVectorStore

        store = InMemoryVectorStore(embeddings)
        store.add_documents(chunks, ids=ids)
        if verbose:
            print(f"InMemoryVectorStore: indexed {len(chunks)} chunks")
    if type(store).__name__ == "Chroma":
        _STORES[key] = store
    return store


def _search(
    store, query: str, k: int, patient_id: str | None
) -> list[tuple[Document, float]]:
    kwargs: dict[str, object] = {}
    if patient_id:
        if type(store).__name__ == "Chroma":
            kwargs["filter"] = {"patient_id": patient_id}
        else:
            kwargs["filter"] = lambda d: d.metadata.get("patient_id") == patient_id
    if type(store).__name__ == "Chroma":
        return store.similarity_search_with_relevance_scores(query, k=k, **kwargs)
    return store.similarity_search_with_score(
        query, k=k, **kwargs
    )  # InMemoryVectorStore: cosine similarity


# --------------------------------------------------------------------------------------------------
# Query rewriting (fix #3)
# --------------------------------------------------------------------------------------------------

ABBREVIATIONS = {
    "SOB": "shortness of breath",
    "DOE": "dyspnea on exertion",
    "c/o": "complains of",
    "CP": "chest pain",
    "NC": "nasal cannula",
    "RA": "room air",
    "HOB": "head of bed",
    "BLE": "bilateral lower extremities",
    "VSS": "vital signs stable",
    "AAOx3": "alert and oriented x3",
    "I&O": "intake and output",
    "UOP": "urine output",
    "CXR": "chest x-ray",
    "NPO": "nothing by mouth",
    "PRN": "as needed",
    "amb": "ambulated",
    "pt": "patient",
    "c": "with",
    "s": "without",
    "tol": "tolerated",
    "bil": "bilateral",
    "MD": "physician",
    "RN": "nurse",
    "add'l": "additional",
    "↑": "increased / raised",
    "↓": "decreased",
}

_REWRITE_PROMPT = """You rewrite a clinician's question into short search queries for a chart search engine.
Nursing notes use heavy shorthand, and later addenda can revise earlier findings. Produce 4 alternative
queries, one per line, no numbering:
1) the question in clinical shorthand (e.g. "shortness of breath" -> "c/o SOB", oxygen -> "NC", "RA")
2) the key clinical terms with common synonyms
3) a short keyword query
4) a query for later updates that could change the answer (addendum, result, removed, discontinued, revised)
Shorthand glossary: {glossary}

Question: {question}"""


def rewrite_query(question: str) -> list[str]:
    glossary = ", ".join(f"{k}={v}" for k, v in ABBREVIATIONS.items())
    try:
        text = (
            get_model()
            .invoke(_REWRITE_PROMPT.format(glossary=glossary, question=question))
            .content
        )
        if isinstance(text, list):
            text = " ".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in text
            )
        variants = [
            re.sub(r"^\d+[).]\s*", "", ln.strip(" -•\t"))
            for ln in str(text).splitlines()
            if ln.strip()
        ][:4]
    except Exception:  # noqa: BLE001  # rewriting is an optimization; never fail retrieval because of it
        variants = []
    return [question, *variants]


# --------------------------------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------------------------------


def _chunk_key(doc: Document) -> str:
    return f"{doc.metadata.get('doc_id')}::{doc.metadata.get('chunk')}"


def _fetch_k(config: RetrievalConfig) -> int:
    """Nearest-neighbor width. Date-aware configs over-fetch so recency ranking sees newer notes."""
    if not config.date_aware:
        return config.k
    return max(config.k * _DATE_AWARE_OVERFETCH_FACTOR, _DATE_AWARE_MIN_CANDIDATES)


def _result_limit(config: RetrievalConfig) -> int:
    return config.k + 2 if config.query_rewrite else config.k


def _select_date_aware(candidates: list[Document], limit: int) -> list[Document]:
    """Recency-aware selection over a similarity-ordered candidate pool.

    The newest documents in the pool occupy reserved slots so a newer relevant note is not
    dropped just because older notes ranked higher by embedding similarity. Remaining slots
    are filled in the original relevance order. The returned list is newest first.
    """
    unique: list[Document] = []
    seen: set[str] = set()
    for doc in candidates:
        key = _chunk_key(doc)
        if key in seen:
            continue
        seen.add(key)
        unique.append(doc)
    if not unique or limit <= 0:
        return []
    keep = min(limit, len(unique))
    recency_slots = min(keep, max(1, keep // 2))
    newest = sorted(unique, key=lambda d: d.metadata.get("date") or "", reverse=True)
    selected: list[Document] = []
    selected_keys: set[str] = set()
    for doc in newest[:recency_slots]:
        selected.append(doc)
        selected_keys.add(_chunk_key(doc))
    for doc in unique:
        if len(selected) >= keep:
            break
        key = _chunk_key(doc)
        if key in selected_keys:
            continue
        selected.append(doc)
        selected_keys.add(key)
    selected.sort(key=lambda d: d.metadata.get("date") or "", reverse=True)
    return selected


def retrieve(
    question: str, patient_id: str | None, config: RetrievalConfig = BASELINE
) -> list[Document]:
    """Top-k chunks for `question`, filtered to `patient_id` when given, with all of config's fixes.

    When `date_aware` is set, nearest-neighbor search over-fetches a larger candidate pool,
    recency-aware ranking keeps newer notes that missed the original top-k cutoff, and the
    returned passages are ordered newest first.
    """
    if config.bind_patient and not (isinstance(patient_id, str) and patient_id.strip()):
        return []
    store = build_vectorstore(config, verbose=False)
    fetch_k = _fetch_k(config)
    result_k = _result_limit(config)
    if not config.query_rewrite:
        candidates = [doc for doc, _ in _search(store, question, fetch_k, patient_id)]
    else:
        # Reciprocal rank fusion: every query variant contributes its own top hits. Pooling raw similarity
        # scores instead would let plain-English documents crowd out shorthand-only matches (nursing notes).
        fused: dict[str, list] = {}
        for q in rewrite_query(question):
            for rank, (doc, _score) in enumerate(
                _search(store, q, fetch_k, patient_id)
            ):
                key = _chunk_key(doc)
                entry = fused.setdefault(key, [doc, 0.0])
                entry[1] += 1.0 / (60 + rank)
        ranked = sorted(fused.values(), key=lambda pair: pair[1], reverse=True)
        candidates = [doc for doc, _ in ranked]
    if config.date_aware:
        top = _select_date_aware(candidates, result_k)
    else:
        top = candidates[:result_k]
    return mask_documents(top)


def format_docs(docs: list[Document], config: RetrievalConfig = BASELINE) -> str:
    """Render retrieved chunks for the model. Each one gets a citation key: `[doc_id#section]`.
    The date-aware fix also shows each source's date, newest first.

    Citation keys come from Document metadata (unmasked). Passage text is masked with the
    shared demonstration-level policy before it is concatenated, so names in chart headers
    do not reach the model or a trace.
    """
    if not docs:
        return "No matching passages found in this patient's record."
    blocks = []
    for d in docs:
        m = d.metadata
        cite = f"[source: {m['doc_id']}#{m['section']}]"
        if config.date_aware:
            cite += f" (date: {m['date']}, {m['doc_type']}, {m['department']})"
        content, _ = mask_text(d.page_content)
        blocks.append(f"{cite}\n{content}")
    return "\n\n---\n\n".join(blocks)


DATE_AWARE_RULES = """
## Recency
Every source shows its date. Records change over time. When sources disagree, the MOST RECENT dated
document is the current truth; say what changed and when, and call out the older document as outdated.
For "current" questions, LEAD with the current state as of the newest document (e.g. "Currently on X,
started <date>"), then list anything discontinued or superseded separately, with its end date.
A note written "today" happened on that note's date. State dates for every fact you report."""


def config_summary(config: RetrievalConfig) -> dict:
    return asdict(config)
