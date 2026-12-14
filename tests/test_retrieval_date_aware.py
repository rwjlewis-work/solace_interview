"""Date-aware retrieval must keep a newer relevant note that missed the initial top-k cutoff."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from utils.retrieval import BASELINE, IMPROVED_V1, RetrievalConfig, retrieve


def _chunk(doc_id: str, date: str, text: str, chunk: int = 0) -> Document:
    return Document(
        page_content=text,
        metadata={
            "doc_id": doc_id,
            "patient_id": "NH-1042",
            "section": "header",
            "chunk": chunk,
            "date": date,
            "doc_type": "progress_note",
            "department": "medicine",
        },
    )


class DateAwareRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.older = [
            _chunk(
                "NH-1042-01-medication-list",
                "2025-01-10",
                "Coagulor remains active",
                chunk=i,
            )
            for i in range(4)
        ]
        self.newer = _chunk(
            "NH-1042-04-progress-note",
            "2025-03-14",
            "Coagulor discontinued; Thrombelix 2.5 mg BID started",
        )

    def _search_by_k(self, store, query, k, patient_id):
        # Initial nearest-neighbor window of k=4 contains only older notes.
        # A newer clinically relevant progress note appears only after over-fetch.
        ranked = [(doc, 0.95 - i * 0.01) for i, doc in enumerate(self.older)]
        if k > 4:
            ranked.append((self.newer, 0.41))
        return ranked[:k]

    def test_date_aware_overfetch_includes_newer_note_outside_initial_k(self):
        config = RetrievalConfig(name="dated", k=4, date_aware=True)
        with patch("utils.retrieval.build_vectorstore", return_value=object()):
            with patch(
                "utils.retrieval._search", side_effect=self._search_by_k
            ) as search:
                docs = retrieve("current anticoagulant?", "NH-1042", config)
        self.assertGreater(search.call_args.args[2], config.k)
        ids = [doc.metadata["doc_id"] for doc in docs]
        self.assertIn("NH-1042-04-progress-note", ids)
        self.assertIn("Thrombelix", " ".join(doc.page_content for doc in docs))
        dates = [doc.metadata["date"] for doc in docs]
        self.assertEqual(dates, sorted(dates, reverse=True))

    def test_baseline_top_k_can_omit_newer_note_before_date_sort(self):
        config = BASELINE.with_(k=4, date_aware=False)
        with patch("utils.retrieval.build_vectorstore", return_value=object()):
            with patch(
                "utils.retrieval._search", side_effect=self._search_by_k
            ) as search:
                docs = retrieve("current anticoagulant?", "NH-1042", config)
        self.assertEqual(config.k, search.call_args.args[2])
        ids = [doc.metadata["doc_id"] for doc in docs]
        self.assertNotIn("NH-1042-04-progress-note", ids)

    def test_improved_v1_retrieve_uses_date_aware_overfetch(self):
        with patch("utils.retrieval.build_vectorstore", return_value=object()):
            with patch(
                "utils.retrieval._search", side_effect=self._search_by_k
            ) as search:
                docs = retrieve("current anticoagulant?", "NH-1042", IMPROVED_V1)
        self.assertGreater(search.call_args.args[2], IMPROVED_V1.k)
        self.assertIn(
            "NH-1042-04-progress-note", [doc.metadata["doc_id"] for doc in docs]
        )

    def test_query_rewrite_date_aware_overfetch_includes_newer_note(self):
        config = IMPROVED_V1.with_(query_rewrite=True, k=4)
        with patch("utils.retrieval.build_vectorstore", return_value=object()):
            with patch(
                "utils.retrieval.rewrite_query", return_value=["current anticoagulant?"]
            ):
                with patch(
                    "utils.retrieval._search", side_effect=self._search_by_k
                ) as search:
                    docs = retrieve("current anticoagulant?", "NH-1042", config)
        self.assertGreater(search.call_args.args[2], config.k)
        self.assertIn(
            "NH-1042-04-progress-note", [doc.metadata["doc_id"] for doc in docs]
        )
        dates = [doc.metadata["date"] for doc in docs]
        self.assertEqual(dates, sorted(dates, reverse=True))


if __name__ == "__main__":
    unittest.main()
