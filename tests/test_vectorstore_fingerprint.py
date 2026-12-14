"""Collection identity must change when chart files change, even if chunk count does not."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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

        with patch("utils.retrieval.get_embeddings", return_value=object()):
            with patch("utils.retrieval.chunk_corpus", return_value=[]):
                with patch("langchain_chroma.Chroma", side_effect=boom):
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
