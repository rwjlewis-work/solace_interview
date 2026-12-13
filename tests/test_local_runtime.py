"""Local Ollama pin ignores leftover hosted .env specs without writing .env."""
from __future__ import annotations

import os
import unittest

from utils.setup import ensure_local_runtime


class LocalRuntimeTests(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in (
            "LABS_MODEL", "LABS_EMBEDDINGS", "LABS_JUDGE_MODEL", "LANGSMITH_TRACING",
        )}

    def tearDown(self):
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_hosted_specs_are_replaced_in_process(self):
        os.environ["LABS_MODEL"] = "openai:gpt-4o"
        os.environ["LABS_EMBEDDINGS"] = "openai:text-embedding-3-small"
        os.environ["LABS_JUDGE_MODEL"] = "openai:gpt-4o"
        pinned = ensure_local_runtime(tracing=False)
        self.assertEqual(["LABS_MODEL", "LABS_EMBEDDINGS", "LABS_JUDGE_MODEL"], pinned)
        self.assertTrue(os.environ["LABS_MODEL"].startswith("ollama:"))
        self.assertTrue(os.environ["LABS_EMBEDDINGS"].startswith("ollama:"))
        self.assertEqual("false", os.environ["LANGSMITH_TRACING"])


if __name__ == "__main__":
    unittest.main()
