import json
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from chart_qa_graph import mask_phi, with_entry_masking
from utils.phi import (
    NON_TEXT_INPUT_REJECTED,
    NonTextInputRejected,
    mask_cited_payload,
    mask_documents,
    mask_entry_state,
    mask_text,
)
from utils.retrieval import BASELINE, format_docs, retrieve


class EntryMaskingTests(unittest.TestCase):
    def test_masks_question_and_keeps_record_key(self):
        out = mask_entry_state(
            {
                "question": "Pt Walter Ingersoll, DOB 11/02/1948 (chart NH-1042): current anticoagulant?",
                "patient_id": "NH-1042",
            }
        )
        self.assertIn("[NAME]", out["question"])
        self.assertIn("[DOB]", out["question"])
        self.assertIn("NH-1042", out["question"])
        self.assertNotIn("Ingersoll", out["question"])
        self.assertIn("name", out["masked"])
        self.assertIn("dob", out["masked"])

    def test_masks_chat_messages(self):
        out = mask_entry_state(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Call Mr. Ingersoll at 555-123-4567 about NH-1042",
                    }
                ],
            }
        )
        content = out["messages"][0]["content"]
        self.assertIn("[NAME]", content)
        self.assertIn("[PHONE]", content)
        self.assertIn("NH-1042", content)
        self.assertNotIn("Ingersoll", content)

    def test_masks_list_based_text_blocks(self):
        image = {
            "type": "image_url",
            "image_url": {"url": "https://example.invalid/chart.png"},
        }
        out = mask_entry_state(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Pt Walter Ingersoll, DOB 11/02/1948 (chart NH-1042)",
                            },
                            image,
                            "Call Mr. Ingersoll at 555-123-4567",
                        ],
                    }
                ],
            }
        )
        content = out["messages"][0]["content"]
        self.assertIn("[NAME]", content[0]["text"])
        self.assertIn("[DOB]", content[0]["text"])
        self.assertIn("NH-1042", content[0]["text"])
        self.assertNotIn("Ingersoll", content[0]["text"])
        self.assertEqual({"type": "text", "text": "[NON-TEXT]"}, content[1])
        self.assertNotIn("example.invalid", str(content))
        self.assertIn("[NAME]", content[2])
        self.assertIn("[PHONE]", content[2])
        self.assertNotIn("Ingersoll", content[2])

    def test_masks_human_message_content_blocks(self):
        message = HumanMessage(
            content=[
                {"type": "text", "text": "Summarize the chart for Walter Ingersoll"},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.invalid/note.png"},
                },
            ]
        )
        out = mask_entry_state({"messages": [message]})
        masked = out["messages"][0]
        self.assertIn("[NAME]", masked.content[0]["text"])
        self.assertNotIn("Ingersoll", masked.content[0]["text"])
        self.assertEqual({"type": "text", "text": "[NON-TEXT]"}, masked.content[1])
        self.assertNotIn("example.invalid", str(masked.content[1]))

    def test_mask_phi_rejects_image_inputs(self):
        with self.assertRaises(NonTextInputRejected) as raised:
            mask_phi(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Summarize the chart"},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": "https://example.invalid/note.png"
                                    },
                                },
                            ],
                        }
                    ],
                }
            )
        self.assertEqual(NON_TEXT_INPUT_REJECTED, str(raised.exception))

    def test_mask_phi_rejects_image_content_in_question(self):
        image_question = [
            {"type": "text", "text": "Summarize the chart"},
            {
                "type": "image_url",
                "image_url": {"url": "https://example.invalid/note.png"},
            },
        ]
        with self.assertRaises(NonTextInputRejected) as raised:
            mask_phi({"question": image_question, "patient_id": "NH-1042"})
        self.assertEqual(NON_TEXT_INPUT_REJECTED, str(raised.exception))

    def test_mask_entry_state_rejects_non_string_question(self):
        with self.assertRaises(NonTextInputRejected):
            mask_entry_state(
                {
                    "question": [
                        {
                            "type": "text",
                            "text": "Pt Walter Ingersoll, DOB 11/02/1948 (chart NH-1042)",
                        },
                    ],
                }
            )
        with self.assertRaises(NonTextInputRejected):
            mask_entry_state(
                {
                    "question": {
                        "type": "image_url",
                        "image_url": {"url": "https://example.invalid/chart.png"},
                    },
                }
            )

    def test_entry_wrapper_does_not_run_inner_graph_for_image_inputs(self):
        from langgraph.graph import END, START, StateGraph
        from typing_extensions import TypedDict

        class AgentState(TypedDict, total=False):
            messages: list
            patient_id: str | None

        seen = {"ran": False}

        def inner(state: AgentState) -> dict:
            seen["ran"] = True
            return {}

        builder = StateGraph(AgentState)
        builder.add_node("inner", inner)
        builder.add_edge(START, "inner")
        builder.add_edge("inner", END)
        wrapped = with_entry_masking(builder.compile(), name="chart_qa_agent")
        with self.assertRaises(NonTextInputRejected):
            wrapped.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "current anticoagulant?"},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": "https://example.invalid/chart.png"
                                    },
                                },
                            ],
                        }
                    ],
                    "patient_id": "NH-1042",
                },
                {"configurable": {"thread_id": "reject-image"}},
            )
        self.assertFalse(seen["ran"])

    def test_entry_wrapper_rejects_image_content_in_question(self):
        from langgraph.graph import END, START, StateGraph
        from typing_extensions import TypedDict

        class RagLikeState(TypedDict, total=False):
            question: str
            patient_id: str | None

        seen = {"ran": False}

        def inner(state: RagLikeState) -> dict:
            seen["ran"] = True
            return {}

        builder = StateGraph(RagLikeState)
        builder.add_node("inner", inner)
        builder.add_edge(START, "inner")
        builder.add_edge("inner", END)
        wrapped = with_entry_masking(builder.compile(), name="chart_qa_rag")
        with self.assertRaises(NonTextInputRejected):
            wrapped.invoke(
                {
                    "question": [
                        {"type": "text", "text": "current anticoagulant?"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.invalid/chart.png"},
                        },
                    ],
                    "patient_id": "NH-1042",
                }
            )
        self.assertFalse(seen["ran"])

    def test_mask_text_is_the_shared_implementation(self):
        masked, kinds = mask_text("DOB 11/02/1948")
        self.assertEqual(
            masked, mask_entry_state({"question": "DOB 11/02/1948"})["question"]
        )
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
        docs = mask_documents(
            [self._note("# Reconciled Medication List — Walter Ingersoll (NH-1042)")]
        )
        self.assertNotIn("Ingersoll", docs[0].page_content)
        self.assertIn("[NAME]", docs[0].page_content)
        self.assertIn("NH-1042", docs[0].page_content)
        self.assertEqual("NH-1042-01-medication-list", docs[0].metadata["doc_id"])
        self.assertEqual("header", docs[0].metadata["section"])

    def test_format_docs_cites_unmasked_ids_and_masks_passage_text(self):
        text = format_docs(
            [
                self._note(
                    "# Reconciled Medication List — Walter Ingersoll (NH-1042)\nThrombelix"
                )
            ],
            BASELINE,
        )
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
        body = json.dumps(
            {"id": "ms-2", "patient": "Walter Ingersoll", "medication": "Thrombelix"}
        )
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
        with patch(
            "chart_qa_graph.load_fhir", return_value={"MedicationStatement": [row]}
        ):
            out = lookup_structured_record.func(
                "NH-1042", "MedicationStatement", contains="Thrombelix", runtime=None
            )
        self.assertIn("[source: fhir/NH-1042.json#ms-2]", out)
        self.assertIn("Thrombelix", out)
        self.assertNotIn("Ingersoll", out)


if __name__ == "__main__":
    unittest.main()
