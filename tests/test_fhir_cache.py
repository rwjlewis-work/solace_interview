"""FHIR JSON cache must follow source-file edits, replacements, and deletions."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from utils.corpus import load_fhir


def _write_record(path: Path, medication: str) -> None:
    path.write_text(
        json.dumps(
            {
                "patient": {"id": path.stem},
                "MedicationStatement": [{"id": "ms-1", "medication": medication}],
            }
        ),
        encoding="utf-8",
    )


class FhirCacheInvalidationTests(unittest.TestCase):
    def setUp(self):
        load_fhir.cache_clear()

    def tearDown(self):
        load_fhir.cache_clear()

    def test_edit_is_visible_without_process_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            fhir_dir = Path(tmp)
            path = fhir_dir / "NH-1042.json"
            _write_record(path, "Coagulor")
            with patch("utils.corpus.FHIR_DIR", fhir_dir):
                first = load_fhir("NH-1042")
                _write_record(path, "Thrombelix")
                stat = path.stat()
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
                second = load_fhir("NH-1042")
        self.assertEqual("Coagulor", first["MedicationStatement"][0]["medication"])
        self.assertEqual("Thrombelix", second["MedicationStatement"][0]["medication"])

    def test_same_size_replacement_with_preserved_mtime_reloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            fhir_dir = Path(tmp)
            path = fhir_dir / "NH-1042.json"
            _write_record(path, "Med-AAAA")
            with patch("utils.corpus.FHIR_DIR", fhir_dir):
                first = load_fhir("NH-1042")
                before = path.stat()
                _write_record(path, "Med-BBBB")
                after_write = path.stat()
                self.assertEqual(before.st_size, after_write.st_size)
                os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
                restored = path.stat()
                self.assertEqual(before.st_size, restored.st_size)
                self.assertEqual(before.st_mtime_ns, restored.st_mtime_ns)
                second = load_fhir("NH-1042")
        self.assertEqual("Med-AAAA", first["MedicationStatement"][0]["medication"])
        self.assertEqual("Med-BBBB", second["MedicationStatement"][0]["medication"])

    def test_replacement_with_same_patient_file_reloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            fhir_dir = Path(tmp)
            path = fhir_dir / "NH-1042.json"
            _write_record(path, "Coagulor")
            with patch("utils.corpus.FHIR_DIR", fhir_dir):
                load_fhir("NH-1042")
                path.unlink()
                _write_record(path, "Thrombelix")
                record = load_fhir("NH-1042")
        self.assertEqual("Thrombelix", record["MedicationStatement"][0]["medication"])

    def test_deleted_file_is_not_served_from_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            fhir_dir = Path(tmp)
            path = fhir_dir / "NH-1042.json"
            _write_record(path, "Coagulor")
            with patch("utils.corpus.FHIR_DIR", fhir_dir):
                load_fhir("NH-1042")
                path.unlink()
                with self.assertRaises(KeyError):
                    load_fhir("NH-1042")

    def test_read_retries_when_file_changes_during_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            fhir_dir = Path(tmp)
            path = fhir_dir / "NH-1042.json"
            _write_record(path, "Coagulor")
            real_read = Path.read_text
            reads = {"count": 0}

            def racing_read(target: Path, *args, **kwargs):
                text = real_read(target, *args, **kwargs)
                if target.name == "NH-1042.json":
                    reads["count"] += 1
                    if reads["count"] == 1:
                        _write_record(path, "Thrombelix")
                        stat = path.stat()
                        os.utime(
                            path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000)
                        )
                return text

            with patch("utils.corpus.FHIR_DIR", fhir_dir):
                with patch.object(Path, "read_text", racing_read):
                    record = load_fhir("NH-1042")
                    cached = load_fhir("NH-1042")
        self.assertEqual("Thrombelix", record["MedicationStatement"][0]["medication"])
        self.assertIs(record, cached)
        self.assertGreaterEqual(reads["count"], 2)

    def test_unchanged_file_reuses_cached_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            fhir_dir = Path(tmp)
            path = fhir_dir / "NH-1042.json"
            _write_record(path, "Thrombelix")
            reads = {"count": 0}
            real_read = Path.read_text

            def counting(target: Path, *args, **kwargs):
                if target.suffix == ".json" and target.name == "NH-1042.json":
                    reads["count"] += 1
                return real_read(target, *args, **kwargs)

            with patch("utils.corpus.FHIR_DIR", fhir_dir):
                with patch.object(Path, "read_text", counting):
                    first = load_fhir("NH-1042")
                    second = load_fhir("NH-1042")
        self.assertIs(first, second)
        self.assertGreaterEqual(reads["count"], 2)
        self.assertEqual("Thrombelix", second["MedicationStatement"][0]["medication"])


if __name__ == "__main__":
    unittest.main()
