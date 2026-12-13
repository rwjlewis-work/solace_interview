import json
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from utils.phi import mask_cited_payload, mask_documents, mask_entry_state, mask_text
from utils.retrieval import BASELINE, format_docs, retrieve


class EntryMaskingTests(unittest.TestCase):
    def test_masks_question_and_keeps_record_key(self):
        out = mask_entry_state({
            "question": "Pt Walter Ingersoll, DOB 11/02/1948 (chart NH-1042): current anticoagulant?",
            "patient_id": "NH-1042",
        })
        self.assertIn("[NAME]", out["question"])
        self.assertIn("[DOB]", out["question"])
        self.assertIn("NH-1042", out["question"])
        self.assertNotIn("Ingersoll", out["question"])
        self.assertIn("name", out["masked"])
        self.assertIn("dob", out["masked"])

    def test_masks_chat_messages(self):
        out = mask_entry_state({
            "messages": [{"role": "user", "content": "Call Mr. Ingersoll at 555-123-4567 about NH-1042"}],
        })
        content = out["messages"][0]["content"]
        self.assertIn("[NAME]", content)
        self.assertIn("[PHONE]", content)
        self.assertIn("NH-1042", content)
        self.assertNotIn("Ingersoll", content)

    def test_masks_list_based_text_blocks(self):
        image = {"type": "image_url", "image_url": {"url": "https://example.invalid/chart.png"}}
        out = mask_entry_state({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Pt Walter Ingersoll, DOB 11/02/1948 (chart NH-1042)"},
                    image,
                    "Call Mr. Ingersoll at 555-123-4567",
                ],
            }],
        })
        content = out["messages"][0]["content"]
        self.assertIn("[NAME]", content[0]["text"])
        self.assertIn("[DOB]", content[0]["text"])
        self.assertIn("NH-1042", content[0]["text"])
        self.assertNotIn("Ingersoll", content[0]["text"])
        self.assertEqual(image, content[1])
        self.assertIn("[NAME]", content[2])
        self.assertIn("[PHONE]", content[2])
        self.assertNotIn("Ingersoll", content[2])

    def test_masks_human_message_content_blocks(self):
        message = HumanMessage(content=[
            {"type": "text", "text": "Summarize the chart for Walter Ingersoll"},
            {"type": "image_url", "image_url": {"url": "https://example.invalid/note.png"}},
        ])
        out = mask_entry_state({"messages": [message]})
        masked = out["messages"][0]
        self.assertIn("[NAME]", masked.content[0]["text"])
        self.assertNotIn("Ingersoll", masked.content[0]["text"])
        self.assertEqual(message.content[1], masked.content[1])

    def test_mask_text_is_the_shared_implementation(self):
        masked, kinds = mask_text("DOB 11/02/1948")
        self.assertEqual(masked, mask_entry_state({"question": "DOB 11/02/1948"})["question"])
        self.assertIn("dob", kinds)


class RetrievedPassageMaskingTests(unittest.TestCase):
    def _note(self, body: str) -> Document:
        return Document(
            page_content=body,
            metadata={
                "doc_id": "NH-1042-01-medication-list",
                "patient_id": "NH-1042",
                "section": "header",
                "chunk": 0,
                "date": "2025-01-10",
                "doc_type": "medication_list",
                "department": "pharmacy",
            },
        )

    def test_mask_documents_masks_body_and_keeps_citation_metadata(self):
        docs = mask_documents([self._note("# Reconciled Medication List — Walter Ingersoll (NH-1042)")])
        self.assertNotIn("Ingersoll", docs[0].page_content)
        self.assertIn("[NAME]", docs[0].page_content)
        self.assertIn("NH-1042", docs[0].page_content)
        self.assertEqual("NH-1042-01-medication-list", docs[0].metadata["doc_id"])
        self.assertEqual("header", docs[0].metadata["section"])

    def test_format_docs_cites_unmasked_ids_and_masks_passage_text(self):
        text = format_docs([self._note("# Reconciled Medication List — Walter Ingersoll (NH-1042)\nThrombelix")], BASELINE)
        self.assertIn("[source: NH-1042-01-medication-list#header]", text)
        self.assertIn("Thrombelix", text)
        self.assertIn("[NAME]", text)
        self.assertNotIn("Ingersoll", text)

    def test_retrieve_masks_passages_before_return(self):
        raw = self._note("Walter Ingersoll started Thrombelix")
        with patch("utils.retrieval.build_vectorstore", return_value=object()):
            with patch("utils.retrieval._search", return_value=[(raw, 0.9)]):
                docs = retrieve("anticoagulant", "NH-1042", BASELINE)
        self.assertEqual("NH-1042-01-medication-list", docs[0].metadata["doc_id"])
        self.assertNotIn("Ingersoll", docs[0].page_content)
        self.assertIn("[NAME]", docs[0].page_content)
        self.assertIn("Thrombelix", docs[0].page_content)


class StructuredRecordMaskingTests(unittest.TestCase):
    def test_citation_prefix_is_preserved_while_payload_names_are_masked(self):
        cite = "[source: fhir/NH-1042.json#ms-2]"
        body = json.dumps({"id": "ms-2", "patient": "Walter Ingersoll", "medication": "Thrombelix"})
        out = mask_cited_payload(cite, body)
        self.assertTrue(out.startswith(cite))
        self.assertIn("ms-2", out)
        self.assertIn("Thrombelix", out)
        self.assertIn("NH-1042", out)
        self.assertNotIn("Ingersoll", out)
        self.assertIn("[NAME]", out)

    def test_lookup_masks_names_in_structured_payload(self):
        from chart_qa_graph import lookup_structured_record

        row = {
            "id": "ms-2",
            "status": "active",
            "patient": "Walter Ingersoll",
            "medication": {"display": "Thrombelix"},
        }
        with patch("chart_qa_graph.load_fhir", return_value={"MedicationStatement": [row]}):
            out = lookup_structured_record.func(
                "NH-1042", "MedicationStatement", contains="Thrombelix", runtime=None
            )
        self.assertIn("[source: fhir/NH-1042.json#ms-2]", out)
        self.assertIn("Thrombelix", out)
        self.assertNotIn("Ingersoll", out)


if __name__ == "__main__":
    unittest.main()
