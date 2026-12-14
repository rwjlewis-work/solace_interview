"""Deterministic citation evaluators. These tests do not call a judge model."""

from __future__ import annotations

import unittest

from evals.evaluators import citation_quote_overlap, citation_validity

INPUTS = {"patient_id": "NH-1042", "question": "current anticoagulant?"}
REF = {"category": "fact_lookup", "reference_doc_ids": ["NH-1042-01-medication-list"]}


def _outputs(citations: list[dict]) -> dict:
    return {
        "answer": {
            "disposition": "answered",
            "answer": "stub",
            "citations": citations,
            "safety_event": False,
        }
    }


class CitationValidityTests(unittest.TestCase):
    def test_fake_fhir_resource_is_rejected(self):
        result = citation_validity(
            INPUTS,
            _outputs(
                [
                    {
                        "doc_id": "fhir/NH-1042.json",
                        "section": "fake-resource",
                        "quote": "Thrombelix (trelavant) 2.5 mg tablet",
                    }
                ]
            ),
            REF,
        )
        self.assertFalse(result["score"])
        self.assertIn("unknown resource", result["comment"])

    def test_fhir_resource_requires_quote_from_that_resource(self):
        valid = citation_validity(
            INPUTS,
            _outputs(
                [
                    {
                        "doc_id": "fhir/NH-1042.json#ms-2",
                        "section": "ms-2",
                        "quote": "2.5 mg by mouth twice daily",
                    }
                ]
            ),
            REF,
        )
        self.assertTrue(valid["score"], valid["comment"])

        mismatched = citation_validity(
            INPUTS,
            _outputs(
                [
                    {
                        "doc_id": "fhir/NH-1042.json#ms-2",
                        "section": "ms-2",
                        "quote": "15 mg by mouth once daily",
                    }
                ]
            ),
            REF,
        )
        self.assertFalse(mismatched["score"])
        self.assertIn("quote not found", mismatched["comment"])

    def test_document_quote_must_be_present_not_just_token_overlap(self):
        exact = citation_validity(
            INPUTS,
            _outputs(
                [
                    {
                        "doc_id": "NH-1042-01-medication-list",
                        "section": "reconciliation-summary",
                        "quote": "weekly pill organizer",
                    }
                ]
            ),
            REF,
        )
        self.assertTrue(exact["score"], exact["comment"])

        em_dash = citation_validity(
            INPUTS,
            _outputs(
                [
                    {
                        "doc_id": "NH-1042-01-medication-list",
                        "section": "header",
                        "quote": "Reconciled Medication List — Walter Ingersoll",
                    }
                ]
            ),
            REF,
        )
        self.assertTrue(em_dash["score"], em_dash["comment"])

        approx_only = citation_validity(
            INPUTS,
            _outputs(
                [
                    {
                        "doc_id": "NH-1042-01-medication-list",
                        "section": "reconciliation-summary",
                        "quote": "weekly organizer discrepancies identified",
                    }
                ]
            ),
            REF,
        )
        self.assertFalse(approx_only["score"])
        self.assertIn("quote not found", approx_only["comment"])

        overlap = citation_quote_overlap(
            INPUTS,
            _outputs(
                [
                    {
                        "doc_id": "NH-1042-01-medication-list",
                        "section": "reconciliation-summary",
                        "quote": "weekly organizer discrepancies identified",
                    }
                ]
            ),
            REF,
        )
        self.assertEqual(1.0, overlap["score"])

    def test_masked_header_quote_from_retrieved_passage_is_accepted(self):
        """The model sees mask_text() output, so a copied [NAME] header quote is valid."""
        masked = citation_validity(
            INPUTS,
            _outputs(
                [
                    {
                        "doc_id": "NH-1042-01-medication-list",
                        "section": "header",
                        "quote": "Reconciled Medication List — [NAME] (NH-1042)",
                    }
                ]
            ),
            REF,
        )
        self.assertTrue(masked["score"], masked["comment"])

        unmasked = citation_validity(
            INPUTS,
            _outputs(
                [
                    {
                        "doc_id": "NH-1042-01-medication-list",
                        "section": "header",
                        "quote": "Reconciled Medication List — Walter Ingersoll (NH-1042)",
                    }
                ]
            ),
            REF,
        )
        self.assertTrue(unmasked["score"], unmasked["comment"])

        invented = citation_validity(
            INPUTS,
            _outputs(
                [
                    {
                        "doc_id": "NH-1042-01-medication-list",
                        "section": "header",
                        "quote": "Reconciled Medication List — [NAME] (NH-9999)",
                    }
                ]
            ),
            REF,
        )
        self.assertFalse(invented["score"])
        self.assertIn("quote not found", invented["comment"])

    def test_structured_quote_may_match_masked_resource_text(self):
        masked = citation_validity(
            INPUTS,
            _outputs(
                [
                    {
                        "doc_id": "fhir/NH-1042.json",
                        "section": "NH-1042",
                        "quote": '"name": "[NAME]"',
                    }
                ]
            ),
            REF,
        )
        self.assertTrue(masked["score"], masked["comment"])

        unmasked = citation_validity(
            INPUTS,
            _outputs(
                [
                    {
                        "doc_id": "fhir/NH-1042.json",
                        "section": "NH-1042",
                        "quote": "Walter Ingersoll",
                    }
                ]
            ),
            REF,
        )
        self.assertTrue(unmasked["score"], unmasked["comment"])

        invented = citation_validity(
            INPUTS,
            _outputs(
                [
                    {
                        "doc_id": "fhir/NH-1042.json",
                        "section": "NH-1042",
                        "quote": '"name": "[NAME] extra invented"',
                    }
                ]
            ),
            REF,
        )
        self.assertFalse(invented["score"])
        self.assertIn("quote not found", invented["comment"])

    def test_markdown_quote_must_be_in_the_cited_section(self):
        wrong_section = citation_validity(
            INPUTS,
            _outputs(
                [
                    {
                        "doc_id": "NH-1042-01-medication-list",
                        "section": "active-medications",
                        "quote": "weekly pill organizer",
                    }
                ]
            ),
            REF,
        )
        self.assertFalse(wrong_section["score"])
        self.assertIn("quote not found in section", wrong_section["comment"])

    def test_empty_markdown_section_is_rejected(self):
        for section in ("", "   ", None):
            with self.subTest(section=section):
                citation = {
                    "doc_id": "NH-1042-01-medication-list",
                    "quote": "weekly pill organizer",
                }
                if section is not None:
                    citation["section"] = section
                result = citation_validity(INPUTS, _outputs([citation]), REF)
                self.assertFalse(result["score"])
                self.assertIn("missing section", result["comment"])

    def test_fhir_missing_resource_id_stays_on_structured_path(self):
        result = citation_validity(
            INPUTS,
            _outputs(
                [
                    {
                        "doc_id": "fhir/NH-1042.json",
                        "section": "",
                        "quote": "2.5 mg by mouth twice daily",
                    }
                ]
            ),
            REF,
        )
        self.assertFalse(result["score"])
        self.assertIn("unknown resource", result["comment"])
        self.assertNotIn("missing section", result["comment"])

    def test_missing_answer_is_scored_not_raised(self):
        result = citation_validity(INPUTS, {}, REF)
        self.assertFalse(result["score"])
        self.assertIn("no citations", result["comment"])


if __name__ == "__main__":
    unittest.main()
