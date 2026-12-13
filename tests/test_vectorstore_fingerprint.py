"""Collection identity must change when chart files change, even if chunk count does not."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from utils.retrieval import BASELINE, _STORES, _collection_name, _corpus_fingerprint, build_vectorstore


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
            with patch("utils.retrieval._build_vectorstore", return_value="rebuilt") as build:
                out = build_vectorstore(BASELINE, verbose=False)
        self.assertEqual("rebuilt", out)
        build.assert_called_once()
        self.assertNotIn(key_a, _STORES)

    def test_rebuild_bypasses_process_cache(self):
        with patch("utils.retrieval._corpus_fingerprint", return_value="aaa"):
            key = _collection_name(BASELINE)
            _STORES[key] = object()
            with patch("utils.retrieval._build_vectorstore", return_value="rebuilt") as build:
                out = build_vectorstore(BASELINE, rebuild=True, verbose=False)
        self.assertEqual("rebuilt", out)
        build.assert_called_once()
        self.assertTrue(build.call_args.kwargs["rebuild"])


if __name__ == "__main__":
    unittest.main()
