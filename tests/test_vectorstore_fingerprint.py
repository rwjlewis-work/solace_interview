"""Collection identity must change when chart files change, even if chunk count does not."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document

from utils.corpus import load_documents
from utils.retrieval import (
    BASELINE,
    CONFIGS,
    IMPROVED_V1,
    _FP_CACHE,
    _STORES,
    _collection_name,
    _corpus_fingerprint,
    _prune_obsolete_chroma_collections,
    _retained_collection_names,
    _search,
    build_vectorstore,
    invalidate_corpus_cache,
)


class CorpusFingerprintTests(unittest.TestCase):
    def test_fingerprint_is_stable_for_unchanged_files(self):
        self.assertEqual(_corpus_fingerprint(), _corpus_fingerprint())
        self.assertEqual(12, len(_corpus_fingerprint()))

    def test_collection_name_changes_when_fingerprint_changes(self):
        with patch("utils.retrieval._corpus_fingerprint", return_value="aaa"):
            name_a = _collection_name(BASELINE)
        with patch("utils.retrieval._corpus_fingerprint", return_value="bbb"):
            name_b = _collection_name(BASELINE)
        self.assertNotEqual(name_a, name_b)
        self.assertTrue(name_a.startswith("chart-naive-500-0-"))
        self.assertTrue(name_b.startswith("chart-naive-500-0-"))


class StoreCacheTests(unittest.TestCase):
    def tearDown(self):
        _STORES.clear()

    def test_process_cache_misses_when_fingerprint_changes(self):
        sentinel = object()
        with patch("utils.retrieval._corpus_fingerprint", return_value="aaa"):
            key_a = _collection_name(BASELINE)
            _STORES[key_a] = sentinel
            self.assertIs(build_vectorstore(BASELINE, verbose=False), sentinel)
        with patch("utils.retrieval._corpus_fingerprint", return_value="bbb"):
            with patch(
                "utils.retrieval._build_vectorstore", return_value="rebuilt"
            ) as build:
                out = build_vectorstore(BASELINE, verbose=False)
        self.assertEqual("rebuilt", out)
        build.assert_called_once()
        self.assertNotIn(key_a, _STORES)

    def test_rebuild_bypasses_process_cache(self):
        with patch("utils.retrieval._corpus_fingerprint", return_value="aaa"):
            key = _collection_name(BASELINE)
            _STORES[key] = object()
            with patch(
                "utils.retrieval._build_vectorstore", return_value="rebuilt"
            ) as build:
                out = build_vectorstore(BASELINE, rebuild=True, verbose=False)
        self.assertEqual("rebuilt", out)
        build.assert_called_once()
        self.assertTrue(build.call_args.kwargs["rebuild"])


class _FakeCollection:
    def __init__(self, name: str):
        self.name = name


class _FakeClient:
    def __init__(self, names: list[str]):
        self.names = list(names)
        self.deleted: list[str] = []

    def list_collections(self):
        return [_FakeCollection(name) for name in self.names]

    def delete_collection(self, name: str):
        self.deleted.append(name)
        self.names.remove(name)


class CollectionRetentionTests(unittest.TestCase):
    def tearDown(self):
        _STORES.clear()

    def test_prune_deletes_obsolete_chart_collections_after_success(self):
        current = _collection_name(BASELINE)
        stale = current[:-1] + ("0" if current[-1] != "0" else "1")
        other_config = _collection_name(IMPROVED_V1)
        client = _FakeClient([current, stale, other_config, "unrelated-collection"])
        store = type("Store", (), {"_client": client})()
        _STORES[stale] = object()
        keep = _retained_collection_names(BASELINE, current)
        _prune_obsolete_chroma_collections(store, keep)
        self.assertEqual([stale], client.deleted)
        self.assertIn(current, client.names)
        self.assertIn(other_config, client.names)
        self.assertIn("unrelated-collection", client.names)
        self.assertNotIn(stale, _STORES)

    def test_retained_names_include_current_fingerprint_for_known_configs(self):
        current = _collection_name(BASELINE)
        keep = _retained_collection_names(BASELINE, current)
        self.assertEqual(
            keep, {current, *(_collection_name(cfg) for cfg in CONFIGS.values())}
        )

    def test_failed_chroma_build_does_not_prune(self):
        _STORES.clear()
        pruned = {"called": False}

        def boom(*args, **kwargs):
            raise RuntimeError("chroma down")

        def mark_prune(*args, **kwargs):
            pruned["called"] = True

        # CI omits the optional langchain-chroma backend. Patching that module
        # by name would import it and raise ModuleNotFoundError before the
        # vector-store fallback path runs.
        fake_chroma = types.ModuleType("langchain_chroma")
        fake_chroma.Chroma = boom

        with patch.dict(sys.modules, {"langchain_chroma": fake_chroma}):
            with patch("utils.retrieval.get_embeddings", return_value=object()):
                with patch("utils.retrieval.chunk_corpus", return_value=[]):
                    with patch(
                        "utils.retrieval._prune_obsolete_chroma_collections",
                        side_effect=mark_prune,
                    ):
                        with patch(
                            "langchain_core.vectorstores.InMemoryVectorStore"
                        ) as memory:
                            memory.return_value = type(
                                "Memory",
                                (),
                                {"add_documents": lambda self, *a, **k: None},
                            )()
                            build_vectorstore(BASELINE, verbose=False)
        self.assertFalse(pruned["called"])

    def test_inmemory_fallback_is_not_cached_across_builds(self):
        _STORES.clear()
        memory_store = type(
            "Memory", (), {"add_documents": lambda self, *a, **k: None}
        )()

        class Chroma:
            def __init__(self, *args, **kwargs):
                self._collection = type("Collection", (), {"count": lambda self: 0})()

            def add_documents(self, *args, **kwargs):
                return None

            def reset_collection(self):
                return None

        chroma_store = Chroma()

        def boom(*args, **kwargs):
            raise RuntimeError("chroma down")

        fake_down = types.ModuleType("langchain_chroma")
        fake_down.Chroma = boom
        with patch.dict(sys.modules, {"langchain_chroma": fake_down}):
            with patch("utils.retrieval.get_embeddings", return_value=object()):
                with patch("utils.retrieval.chunk_corpus", return_value=[]):
                    with patch(
                        "langchain_core.vectorstores.InMemoryVectorStore",
                        return_value=memory_store,
                    ):
                        first = build_vectorstore(BASELINE, verbose=False)
        self.assertIs(first, memory_store)
        self.assertEqual({}, _STORES)

        fake_up = types.ModuleType("langchain_chroma")
        fake_up.Chroma = lambda *args, **kwargs: chroma_store
        with patch.dict(sys.modules, {"langchain_chroma": fake_up}):
            with patch("utils.retrieval.get_embeddings", return_value=object()):
                with patch("utils.retrieval.chunk_corpus", return_value=[]):
                    with patch("utils.retrieval._prune_obsolete_chroma_collections"):
                        second = build_vectorstore(BASELINE, verbose=False)
        self.assertIs(second, chroma_store)
        self.assertIs(_STORES[_collection_name(BASELINE)], chroma_store)


class _FakeChromaClient:
    def __init__(self, collections: dict[str, list[Document]]):
        self.collections = collections

    def list_collections(self):
        return [types.SimpleNamespace(name=name) for name in self.collections]

    def delete_collection(self, name: str):
        self.collections.pop(name, None)


class RebuildConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.chroma_dir = Path(self._tmp.name)
        self.collections: dict[str, list[Document]] = {}
        self.reset_names: list[str] = []
        self.index_started = threading.Event()
        self.allow_index = threading.Event()
        self._live_maps = patch.multiple(
            "utils.retrieval",
            CHROMA_DIR=self.chroma_dir,
            _LIVE_MAP_DIR=None,
        )
        self._live_maps.start()
        from utils import retrieval as retrieval_mod

        retrieval_mod._LIVE_COLLECTIONS.clear()
        retrieval_mod._PREVIOUS_COLLECTIONS.clear()
        retrieval_mod._STORES.clear()

    def tearDown(self):
        from utils import retrieval as retrieval_mod

        retrieval_mod._STORES.clear()
        retrieval_mod._LIVE_COLLECTIONS.clear()
        retrieval_mod._PREVIOUS_COLLECTIONS.clear()
        retrieval_mod._LIVE_MAP_DIR = None
        self._live_maps.stop()
        self._tmp.cleanup()

    def _chunk(self, text: str, chunk: int) -> Document:
        return Document(
            page_content=text,
            metadata={
                "doc_id": f"NH-1001-0{chunk + 1}-progress-note",
                "chunk": chunk,
                "patient_id": "NH-1001",
            },
        )

    def _install_fake_chroma(self, *, block_rebuild_index: bool):
        collections = self.collections
        reset_names = self.reset_names
        index_started = self.index_started
        allow_index = self.allow_index
        client = _FakeChromaClient(collections)

        class Chroma:
            def __init__(self, collection_name, **kwargs):
                self._collection_name = collection_name
                collections.setdefault(collection_name, [])
                self._client = client
                self._collection = self

            def count(self):
                return len(collections[self._collection_name])

            def reset_collection(self):
                reset_names.append(self._collection_name)
                collections[self._collection_name] = []

            def add_documents(self, chunks, ids=None):
                if block_rebuild_index and "--rebuild-" in self._collection_name:
                    index_started.set()
                    if not allow_index.wait(timeout=5):
                        raise TimeoutError("rebuild index was not released")
                collections[self._collection_name].extend(chunks)

            def similarity_search_with_relevance_scores(self, query, k=4, filter=None):
                docs = list(collections[self._collection_name])
                if isinstance(filter, dict) and filter.get("patient_id"):
                    docs = [
                        doc
                        for doc in docs
                        if doc.metadata.get("patient_id") == filter["patient_id"]
                    ]
                return [(doc, 1.0) for doc in docs[:k]]

        fake_mod = types.ModuleType("langchain_chroma")
        setattr(fake_mod, "Chroma", Chroma)
        return patch.dict(sys.modules, {"langchain_chroma": fake_mod})

    def test_rebuild_keeps_previous_collection_searchable_until_switch(self):
        old_chunks = [self._chunk("old anticoagulant Coagulor", 0)]
        new_chunks = [self._chunk("new anticoagulant Thrombelix", 0)]
        current_chunks = {"docs": old_chunks}

        with self._install_fake_chroma(block_rebuild_index=True):
            with patch("utils.retrieval.get_embeddings", return_value=object()):
                with patch(
                    "utils.retrieval.chunk_corpus",
                    side_effect=lambda config: list(current_chunks["docs"]),
                ):
                    live = build_vectorstore(BASELINE, verbose=False)
                    live_name = live._collection_name
                    self.assertEqual(
                        ["old anticoagulant Coagulor"],
                        [doc.page_content for doc, _ in _search(live, "dose", 4, None)],
                    )
                    current_chunks["docs"] = new_chunks
                    errors: list[BaseException] = []

                    def rebuild():
                        try:
                            build_vectorstore(BASELINE, rebuild=True, verbose=False)
                        except BaseException as exc:  # noqa: BLE001
                            errors.append(exc)

                    worker = threading.Thread(target=rebuild)
                    worker.start()
                    self.assertTrue(self.index_started.wait(timeout=5))
                    during = [
                        doc.page_content for doc, _ in _search(live, "dose", 4, None)
                    ]
                    self.assertEqual(["old anticoagulant Coagulor"], during)
                    self.assertNotIn(live_name, self.reset_names)
                    self.assertEqual(1, len(self.collections[live_name]))
                    self.allow_index.set()
                    worker.join(timeout=5)
                    self.assertFalse(worker.is_alive())
                    self.assertEqual([], errors)
                    rebuilt = build_vectorstore(BASELINE, verbose=False)
                    after = [
                        doc.page_content for doc, _ in _search(rebuilt, "dose", 4, None)
                    ]
                    still_old = [
                        doc.page_content for doc, _ in _search(live, "dose", 4, None)
                    ]
        self.assertEqual(["new anticoagulant Thrombelix"], after)
        self.assertEqual(["old anticoagulant Coagulor"], still_old)
        self.assertNotEqual(live_name, rebuilt._collection_name)
        self.assertIn(live_name, self.collections)


class FingerprintCacheInvalidationTests(unittest.TestCase):
    def tearDown(self):
        invalidate_corpus_cache()

    def _replace_preserving_stat(self, path: Path, new_bytes: bytes) -> None:
        before = path.stat()
        path.write_bytes(new_bytes)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = path.stat()
        self.assertEqual(before.st_size, after.st_size)
        self.assertEqual(before.st_mtime_ns, after.st_mtime_ns)

    def test_same_size_timestamp_preserving_replace_needs_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "NH-1001"
            folder.mkdir()
            chart = folder / "NH-1001-01-progress-note.md"
            chart.write_bytes(b"anticoagulant: Coagulor!!")
            with patch("utils.retrieval.CHARTS_DIR", Path(tmp)):
                before = _corpus_fingerprint()
                self._replace_preserving_stat(chart, b"anticoagulant: Thrombelix")
                stale = _corpus_fingerprint()
                self.assertEqual(before, stale)
                invalidate_corpus_cache()
                fresh = _corpus_fingerprint()
        self.assertNotEqual(before, fresh)

    def test_rebuild_invalidates_fingerprint_cache_before_collection_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "NH-1001"
            folder.mkdir()
            chart = folder / "NH-1001-01-progress-note.md"
            chart.write_bytes(b"anticoagulant: Coagulor!!")
            with patch("utils.retrieval.CHARTS_DIR", Path(tmp)):
                before_key = _collection_name(BASELINE)
                _STORES[before_key] = object()
                load_documents()
                self._replace_preserving_stat(chart, b"anticoagulant: Thrombelix")
                with patch(
                    "utils.retrieval._build_vectorstore", return_value="rebuilt"
                ) as build:
                    out = build_vectorstore(BASELINE, rebuild=True, verbose=False)
                after_key = build.call_args.args[1]
        self.assertEqual("rebuilt", out)
        self.assertNotEqual(before_key, after_key)
        self.assertNotIn(before_key, _STORES)

    def test_invalidate_clears_document_and_store_caches(self):
        load_documents()
        self.assertGreater(load_documents.cache_info().currsize, 0)
        _STORES["chart-naive-500-0-deadbeef01"] = object()
        _FP_CACHE["stat"] = "fingerprint"
        invalidate_corpus_cache()
        self.assertEqual(0, load_documents.cache_info().currsize)
        self.assertEqual({}, _STORES)
        self.assertEqual({}, _FP_CACHE)


if __name__ == "__main__":
    unittest.main()
