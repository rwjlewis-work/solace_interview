"""Patient IDs used for FHIR lookup must be roster NH-#### values and stay inside FHIR_DIR."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from chart_qa_graph import (
    _clean_patient_id,
    lookup_structured_record,
    resolve_session_patient,
)
from utils.corpus import FHIR_DIR, load_fhir, normalize_patient_id, roster


INVALID_IDS = (
    "",
    "   ",
    "NH-1042.json",
    "NH-1042/../../patients",
    "../patients",
    "..\\patients",
    "NH-1042/../NH-1028",
    str(Path("..") / "patients"),
    "NH-9999",
    "nh-1042",
    "NH-104",
)


def _runtime(patient_id=None):
    context = None if patient_id is None else {"patient_id": patient_id}
    return SimpleNamespace(context=context)


class PatientIdNormalizationTests(unittest.TestCase):
    def test_known_roster_id_is_accepted(self):
        self.assertEqual("NH-1042", normalize_patient_id("NH-1042"))
        self.assertEqual("NH-1042", normalize_patient_id("  NH-1042  "))
        self.assertIn("NH-1042", roster())

    def test_invalid_or_unknown_ids_are_rejected(self):
        for value in INVALID_IDS:
            with self.subTest(value=value):
                self.assertIsNone(normalize_patient_id(value))
                self.assertIsNone(_clean_patient_id(value))

    def test_non_strings_are_rejected(self):
        self.assertIsNone(normalize_patient_id(None))
        self.assertIsNone(normalize_patient_id(1042))


class LoadFhirPathTests(unittest.TestCase):
    def test_known_patient_loads_from_fhir_dir(self):
        record = load_fhir("NH-1042")
        self.assertIsInstance(record, dict)
        self.assertTrue((FHIR_DIR / "NH-1042.json").is_file())

    def test_invalid_ids_are_rejected_before_read(self):
        roster()
        real_read = Path.read_text

        for value in INVALID_IDS:
            if not value.strip():
                continue
            opened: list[Path] = []

            def guarded(path: Path, *args, **kwargs):
                opened.append(path)
                return real_read(path, *args, **kwargs)

            with self.subTest(value=value):
                load_fhir.cache_clear()
                with patch.object(Path, "read_text", guarded):
                    with self.assertRaises((ValueError, KeyError)):
                        load_fhir(value)
                fhir_reads = [
                    p
                    for p in opened
                    if p.suffix == ".json" and p.name != "patients.json"
                ]
                self.assertEqual([], fhir_reads)


class SessionAndLookupTests(unittest.TestCase):
    def test_graph_input_rejects_invalid_patient_id(self):
        self.assertIsNone(resolve_session_patient(graph_patient_id="../patients"))
        self.assertIsNone(resolve_session_patient(runtime=_runtime("../patients")))
        self.assertEqual("NH-1042", resolve_session_patient(graph_patient_id="NH-1042"))

    def test_lookup_rejects_invalid_tool_patient_id(self):
        out = lookup_structured_record.func(
            "../patients", "MedicationStatement", contains="Thrombelix", runtime=None
        )
        self.assertIn("A patient_id is required.", out)
        self.assertNotIn("[source:", out)

    def test_lookup_still_reads_known_patient(self):
        out = lookup_structured_record.func(
            "NH-1042", "MedicationStatement", contains="Thrombelix", runtime=None
        )
        self.assertIn("Thrombelix", out)
        self.assertIn("[source: fhir/NH-1042.json#", out)


if __name__ == "__main__":
    unittest.main()
