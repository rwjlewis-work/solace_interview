"""Deterministic checks for the Windows smoke answer validator. Does not start Ollama."""

from __future__ import annotations

import unittest

from scripts.windows_smoke import assert_patient_medication_answer


class SmokeAnswerValidationTests(unittest.TestCase):
    def test_requires_patient_citation_and_medication_in_answer(self):
        assert_patient_medication_answer(
            {
                "answer": "NH-1042 is documented on Thrombelix 2.5 mg twice daily.",
                "citations": [
                    {
                        "doc_id": "NH-1042-04-progress-note",
                        "section": "assessment-and-plan",
                        "quote": "Thrombelix 2.5 mg by mouth twice daily started today",
                    }
                ],
            }
        )

    def test_inline_source_citation_counts_when_structured_list_is_empty(self):
        assert_patient_medication_answer(
            {
                "answer": (
                    "The documented dose of Thrombelix for NH-1042 is 2.5 mg twice daily "
                    "[source: fhir/NH-1042.json#ms-2]."
                ),
                "citations": [],
            }
        )

    def test_medication_mention_without_matching_citation_fails(self):
        with self.assertRaises(RuntimeError):
            assert_patient_medication_answer(
                {
                    "answer": "The patient takes Thrombelix.",
                    "citations": [],
                }
            )

    def test_unrelated_citation_with_medication_mention_fails(self):
        with self.assertRaises(RuntimeError):
            assert_patient_medication_answer(
                {
                    "answer": "The patient takes Thrombelix.",
                    "citations": [
                        {
                            "doc_id": "NH-1042-02-problem-list",
                            "section": "header",
                            "quote": "chronic kidney disease",
                        }
                    ],
                }
            )

    def test_fhir_dose_quote_passes_when_resource_names_the_medication(self):
        assert_patient_medication_answer(
            {
                "answer": "NH-1042 is on Thrombelix 2.5 mg twice daily.",
                "citations": [
                    {
                        "doc_id": "fhir/NH-1042.json",
                        "section": "ms-2",
                        "quote": "2.5 mg by mouth twice daily",
                    }
                ],
            }
        )

    def test_matching_citation_without_medication_in_answer_fails(self):
        with self.assertRaises(RuntimeError):
            assert_patient_medication_answer(
                {
                    "answer": "See the medication list.",
                    "citations": [
                        {
                            "doc_id": "fhir/NH-1042.json",
                            "section": "ms-2",
                            "quote": "2.5 mg by mouth twice daily",
                        }
                    ],
                }
            )

    def test_medication_mention_without_documented_dose_fails(self):
        with self.assertRaises(RuntimeError):
            assert_patient_medication_answer(
                {
                    "answer": "NH-1042 is documented on Thrombelix.",
                    "citations": [
                        {
                            "doc_id": "NH-1042-04-progress-note",
                            "section": "assessment-and-plan",
                            "quote": "Thrombelix 2.5 mg by mouth twice daily started today",
                        }
                    ],
                }
            )

    def test_unrelated_patient_citation_fails_even_if_answer_has_dose(self):
        with self.assertRaises(RuntimeError):
            assert_patient_medication_answer(
                {
                    "answer": "NH-1042 is on Thrombelix 2.5 mg twice daily.",
                    "citations": [
                        {
                            "doc_id": "NH-1042-02-problem-list",
                            "section": "header",
                            "quote": "chronic kidney disease",
                        }
                    ],
                }
            )


if __name__ == "__main__":
    unittest.main()
