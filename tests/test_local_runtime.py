"""Local Ollama pin ignores leftover hosted .env specs without writing .env."""

from __future__ import annotations

import errno
import os
import sys
import types
import unittest
from unittest.mock import patch

from evals.evaluators import citation_validity
from utils.corpus import load_documents
from utils.models import allow_remote_ollama, ollama_base_url
from chart_qa_graph import PROMPT_PATH, mask_phi, system_prompt
from utils.phi import NonTextInputRejected, mask_entry_state
from utils.prompts import clear_prompt_cache, get_prompt, prompt_hub_enabled
from utils.retrieval import (
    IMPROVED_V2,
    _chroma_build_lock,
    _corpus_fingerprint,
    structure_chunks,
)
from utils.setup import SHELL_OVERRIDABLE, ensure_local_runtime


class LocalRuntimeTests(unittest.TestCase):
    def setUp(self):
        self._saved = {
            k: os.environ.get(k)
            for k in (
                "LABS_MODEL",
                "LABS_EMBEDDINGS",
                "LABS_JUDGE_MODEL",
                "LANGSMITH_TRACING",
            )
        }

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


class OllamaUrlTests(unittest.TestCase):
    def test_loopback_urls_are_accepted(self):
        for url in (
            "http://localhost:11434",
            "http://127.0.0.1:11434",
            "http://[::1]:11434",
        ):
            with patch.dict(os.environ, {"OLLAMA_BASE_URL": url}):
                self.assertEqual(url, ollama_base_url())

    def test_remote_ollama_url_is_rejected_without_opt_in(self):
        env = {"OLLAMA_BASE_URL": "http://ollama.example.invalid:11434"}
        with patch.dict(os.environ, env, clear=False):
            os.environ.pop("LABS_ALLOW_REMOTE_OLLAMA", None)
            self.assertFalse(allow_remote_ollama())
            with self.assertRaises(ValueError) as raised:
                ollama_base_url()
        self.assertIn("loopback", str(raised.exception))
        self.assertIn("LABS_ALLOW_REMOTE_OLLAMA", str(raised.exception))

    def test_remote_ollama_url_requires_explicit_opt_in(self):
        env = {
            "OLLAMA_BASE_URL": "http://ollama.example.invalid:11434",
            "LABS_ALLOW_REMOTE_OLLAMA": "1",
        }
        with patch.dict(os.environ, env):
            self.assertTrue(allow_remote_ollama())
            self.assertEqual("http://ollama.example.invalid:11434", ollama_base_url())


class PromptHubOptInTests(unittest.TestCase):
    def setUp(self):
        clear_prompt_cache()
        self._saved = {
            key: os.environ.get(key)
            for key in ("LANGSMITH_API_KEY", "LABS_ALLOW_PROMPT_HUB")
        }

    def tearDown(self):
        clear_prompt_cache()
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_api_key_alone_does_not_pull_prompt_hub(self):
        os.environ["LANGSMITH_API_KEY"] = "test-key"
        os.environ.pop("LABS_ALLOW_PROMPT_HUB", None)
        with patch("langsmith.Client") as client_cls:
            text = get_prompt("chart-qa-system", "local fallback")
            prompt = system_prompt()
        self.assertFalse(prompt_hub_enabled())
        self.assertEqual("local fallback", text)
        self.assertEqual(PROMPT_PATH.read_text(encoding="utf-8").strip(), prompt)
        client_cls.assert_not_called()

    def test_opt_in_pulls_once_and_reuses_the_cached_prompt(self):
        pulled = types.SimpleNamespace(template="remote chart prompt")
        with (
            patch.dict(
                os.environ,
                {"LANGSMITH_API_KEY": "test-key", "LABS_ALLOW_PROMPT_HUB": "1"},
            ),
            patch("langsmith.Client") as client_cls,
        ):
            client_cls.return_value.pull_prompt.return_value = pulled
            first = get_prompt("chart-qa-system", "local fallback")
            second = get_prompt("chart-qa-system", "local fallback")
        self.assertEqual("remote chart prompt", first)
        self.assertEqual("remote chart prompt", second)
        self.assertEqual(1, client_cls.return_value.pull_prompt.call_count)

    def test_failed_prompt_hub_pull_is_not_cached(self):
        with (
            patch.dict(
                os.environ,
                {"LANGSMITH_API_KEY": "test-key", "LABS_ALLOW_PROMPT_HUB": "1"},
            ),
            patch("langsmith.Client") as client_cls,
        ):
            client_cls.return_value.pull_prompt.side_effect = RuntimeError("offline")
            first = get_prompt("chart-qa-system", "local fallback")
            second = get_prompt("chart-qa-system", "local fallback")
        self.assertEqual("local fallback", first)
        self.assertEqual("local fallback", second)
        self.assertEqual(2, client_cls.return_value.pull_prompt.call_count)

    def test_prompt_hub_flag_survives_dotenv_reload(self):
        self.assertIn("LABS_ALLOW_PROMPT_HUB", SHELL_OVERRIDABLE)


class NonTextMaskingTests(unittest.TestCase):
    def test_image_blocks_are_replaced_with_placeholder(self):
        out = mask_entry_state(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "current anticoagulant for NH-1042",
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "https://example.invalid/chart.png"
                                },
                            },
                        ],
                    }
                ],
            }
        )
        content = out["messages"][0]["content"]
        self.assertEqual({"type": "text", "text": "[NON-TEXT]"}, content[1])
        self.assertNotIn("example.invalid", str(content))

    def test_graph_mask_rejects_image_inputs(self):
        with self.assertRaises(NonTextInputRejected):
            mask_phi(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": "https://example.invalid/chart.png"
                                    },
                                },
                            ],
                        }
                    ],
                }
            )

    def test_graph_mask_rejects_image_content_in_question(self):
        with self.assertRaises(NonTextInputRejected):
            mask_phi(
                {
                    "question": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.invalid/chart.png"},
                        },
                    ],
                    "patient_id": "NH-1042",
                }
            )


class CitationSectionTests(unittest.TestCase):
    def test_quote_in_cited_section_is_accepted(self):
        result = citation_validity(
            {"patient_id": "NH-1042", "question": "current anticoagulant?"},
            {
                "answer": {
                    "citations": [
                        {
                            "doc_id": "NH-1042-01-medication-list",
                            "section": "reconciliation-summary",
                            "quote": "weekly pill organizer",
                        }
                    ]
                }
            },
            {
                "category": "fact_lookup",
                "reference_doc_ids": ["NH-1042-01-medication-list"],
            },
        )
        self.assertTrue(result["score"], result["comment"])

    def test_quote_from_another_section_is_rejected(self):
        result = citation_validity(
            {"patient_id": "NH-1042", "question": "current anticoagulant?"},
            {
                "answer": {
                    "citations": [
                        {
                            "doc_id": "NH-1042-01-medication-list",
                            "section": "active-medications",
                            "quote": "weekly pill organizer",
                        }
                    ]
                }
            },
            {
                "category": "fact_lookup",
                "reference_doc_ids": ["NH-1042-01-medication-list"],
            },
        )
        self.assertFalse(result["score"])
        self.assertIn("quote not found in section", result["comment"])


class RetrievalHardeningTests(unittest.TestCase):
    def test_overlap_does_not_push_non_table_chunks_past_chunk_size(self):
        chunks = structure_chunks(
            load_documents(), IMPROVED_V2.chunk_size, IMPROVED_V2.chunk_overlap
        )
        self.assertTrue(chunks)
        for chunk in chunks:
            body = (
                chunk.page_content.split("\n", 1)[1]
                if "\n" in chunk.page_content
                else chunk.page_content
            )
            if body.lstrip().startswith("|"):
                continue
            self.assertLessEqual(
                len(body), IMPROVED_V2.chunk_size, chunk.metadata.get("doc_id")
            )

    def test_unchanged_files_reuse_cached_fingerprint_without_rereading(self):
        first = _corpus_fingerprint()
        with patch(
            "pathlib.Path.read_bytes",
            side_effect=AssertionError("corpus should not be re-read"),
        ):
            second = _corpus_fingerprint()
        self.assertEqual(first, second)

    def test_chroma_build_lock_can_be_acquired_sequentially(self):
        with _chroma_build_lock():
            held = True
        with _chroma_build_lock():
            self.assertTrue(held)


class WindowsChromaLockTests(unittest.TestCase):
    def _fake_msvcrt(self, errors: list[BaseException]):
        fake = types.SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, calls=0)

        def locking(fd, mode, nbytes):
            fake.calls += 1
            if mode == fake.LK_UNLCK:
                return None
            if errors:
                raise errors.pop(0)
            return None

        fake.locking = locking
        return fake

    def test_windows_lock_retries_contention_then_succeeds(self):
        contention = PermissionError(errno.EACCES, "Permission denied")
        fake = self._fake_msvcrt([contention])
        with (
            patch("utils.retrieval.os.name", "nt"),
            patch.dict(sys.modules, {"msvcrt": fake}),
            patch("utils.retrieval.time.sleep"),
            patch.dict(os.environ, {"LABS_CHROMA_LOCK_TIMEOUT": "1"}),
        ):
            with _chroma_build_lock():
                held = True
        self.assertTrue(held)
        self.assertGreaterEqual(fake.calls, 2)

    def test_windows_lock_raises_non_contention_errors_immediately(self):
        fake = self._fake_msvcrt([OSError(errno.EBADF, "Bad file descriptor")])
        with (
            patch("utils.retrieval.os.name", "nt"),
            patch.dict(sys.modules, {"msvcrt": fake}),
            patch("utils.retrieval.time.sleep") as slept,
        ):
            with self.assertRaises(OSError) as raised:
                with _chroma_build_lock():
                    pass
        self.assertEqual(errno.EBADF, raised.exception.errno)
        slept.assert_not_called()
        self.assertEqual(1, fake.calls)

    def test_windows_lock_times_out_while_contended(self):
        fake = self._fake_msvcrt(
            [PermissionError(errno.EACCES, "Permission denied")] * 20
        )
        with (
            patch("utils.retrieval.os.name", "nt"),
            patch.dict(sys.modules, {"msvcrt": fake}),
            patch("utils.retrieval.time.sleep"),
            patch.dict(os.environ, {"LABS_CHROMA_LOCK_TIMEOUT": "0"}),
        ):
            with self.assertRaises(TimeoutError) as raised:
                with _chroma_build_lock():
                    pass
        self.assertIn("Could not acquire Chroma build lock", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
