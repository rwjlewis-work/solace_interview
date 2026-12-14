"""Runtime corpus loaders must reject files whose identity does not match path or roster."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from utils.corpus import CHARTS_DIR, load_documents, load_fhir, load_policy, parse_doc


def _chart_markdown(*, doc_id: str, patient_id: str) -> str:
    return (
        "---\n"
        f"doc_id: {doc_id}\n"
        f"patient_id: {patient_id}\n"
        "doc_type: progress_note\n"
        "date: 2025-01-10\n"
        "synthetic: true\n"
        "---\n\n"
        "# Progress note\n\n"
        "Synthetic chart text.\n"
    )


class ChartOwnershipTests(unittest.TestCase):
    def test_committed_chart_file_loads(self):
        path = CHARTS_DIR / "NH-1042" / "NH-1042-01-medication-list.md"
        doc = parse_doc(path)
        self.assertEqual("NH-1042-01-medication-list", doc.doc_id)
        self.assertEqual("NH-1042", doc.patient_id)
        source = path.read_text(encoding="utf-8")
        self.assertIn("—", source)
        self.assertIn("—", doc.body)
        self.assertNotIn("â€”", doc.body)

    def test_load_documents_accepts_current_corpus(self):
        docs = load_documents()
        self.assertTrue(docs)
        for doc in docs:
            self.assertEqual(doc.path.parent.name, doc.patient_id)
            self.assertEqual(doc.path.stem, doc.doc_id)

    def test_patient_id_must_match_containing_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "NH-1042"
            folder.mkdir()
            path = folder / "NH-1042-01-progress-note.md"
            path.write_text(
                _chart_markdown(
                    doc_id="NH-1042-01-progress-note", patient_id="NH-1028"
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as raised:
                parse_doc(path)
        self.assertIn("does not match folder", str(raised.exception))

    def test_doc_id_must_match_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "NH-1042"
            folder.mkdir()
            path = folder / "NH-1042-01-progress-note.md"
            path.write_text(
                _chart_markdown(doc_id="NH-1042-99-other-note", patient_id="NH-1042"),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as raised:
                parse_doc(path)
        self.assertIn("does not match filename", str(raised.exception))

    def test_patient_id_must_belong_to_roster(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "NH-9999"
            folder.mkdir()
            path = folder / "NH-9999-01-progress-note.md"
            path.write_text(
                _chart_markdown(
                    doc_id="NH-9999-01-progress-note", patient_id="NH-9999"
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as raised:
                parse_doc(path)
        self.assertIn("approved roster", str(raised.exception))


class FhirOwnershipTests(unittest.TestCase):
    def setUp(self):
        load_fhir.cache_clear()

    def tearDown(self):
        load_fhir.cache_clear()

    def test_committed_record_patient_id_matches_filename(self):
        record = load_fhir("NH-1042")
        self.assertEqual("NH-1042", record["patient"]["id"])

    def test_embedded_patient_id_must_match_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            fhir_dir = Path(tmp)
            path = fhir_dir / "NH-1042.json"
            path.write_text(
                json.dumps(
                    {
                        "patient": {"id": "NH-1028"},
                        "MedicationStatement": [],
                    }
                ),
                encoding="utf-8",
            )
            with patch("utils.corpus.FHIR_DIR", fhir_dir):
                with self.assertRaises(ValueError) as raised:
                    load_fhir("NH-1042")
        self.assertIn("does not match filename", str(raised.exception))

    def test_missing_embedded_patient_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            fhir_dir = Path(tmp)
            path = fhir_dir / "NH-1042.json"
            path.write_text(
                json.dumps({"MedicationStatement": []}),
                encoding="utf-8",
            )
            with patch("utils.corpus.FHIR_DIR", fhir_dir):
                with self.assertRaises(ValueError):
                    load_fhir("NH-1042")


class PolicyPathTests(unittest.TestCase):
    def test_load_policy_reads_a_confined_filename(self):
        text = load_policy("clinical_decision_refusal_policy.md")
        self.assertIn("Clinical Decision Refusal Policy", text)

    def test_load_policy_rejects_parent_path(self):
        with self.assertRaises(ValueError):
            load_policy("../patients.json")


if __name__ == "__main__":
    unittest.main()
