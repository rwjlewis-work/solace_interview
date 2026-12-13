import json
import tempfile
import unittest
import os
from pathlib import Path

os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from partner_onboarding.workflow import build_onboarding_graph, retrieve_policies, validate_payload

ROOT = Path(__file__).resolve().parents[1]


def sample(name):
    return json.loads((ROOT / "examples" / name).read_text(encoding="utf-8"))


class ValidationTests(unittest.TestCase):
    def test_valid_payload_passes(self):
        result = validate_payload(sample("partner_payload_valid.json"))
        self.assertTrue(result["valid"])
        self.assertEqual([], result["findings"])

    def test_invalid_payload_reports_multiple_findings(self):
        result = validate_payload(sample("partner_payload_invalid.json"))
        codes = {item["code"] for item in result["findings"]}
        self.assertFalse(result["valid"])
        self.assertTrue({"REFERENCE_INVALID", "DATETIME_INVALID", "CODING_INCOMPLETE"}.issubset(codes))

    def test_missing_required_field(self):
        payload = sample("partner_payload_valid.json")
        del payload["submission_id"]
        self.assertIn("REQUIRED_FIELD_MISSING", {x["code"] for x in validate_payload(payload)["findings"]})

    def test_unsupported_resource_type(self):
        payload = sample("partner_payload_valid.json")
        payload["resource_type"] = "MedicationRequest"
        self.assertIn("RESOURCE_TYPE_UNSUPPORTED", {x["code"] for x in validate_payload(payload)["findings"]})

    def test_non_object_payload(self):
        self.assertFalse(validate_payload([])["valid"])


class PolicyTests(unittest.TestCase):
    def test_exception_retrieval_returns_actual_cited_policy_passage(self):
        matches = retrieve_policies([{"code": "DATETIME_INVALID", "field": "effectiveDateTime", "message": "invalid date"}])
        self.assertTrue(matches)
        self.assertTrue(any("data_quality_exception_handling.md" == x["source"] for x in matches))
        match = next(x for x in matches if x["source"] == "data_quality_exception_handling.md")
        self.assertIn("invalid calendar dates", match["text"])
        self.assertIn("#", match["citation"])

    def test_clean_submission_retrieves_synthetic_data_policy(self):
        matches = retrieve_policies([])
        self.assertTrue(any(x["source"] == "synthetic_data_and_review.md" for x in matches))

    def test_retrieval_is_ranked_by_query_terms(self):
        matches = retrieve_policies([{"code": "RESOURCE_TYPE_UNSUPPORTED", "field": "resource_type", "message": "unsupported resource type"}])
        self.assertEqual("data_quality_exception_handling.md", matches[0]["source"])


class GraphTests(unittest.TestCase):
    def run_review(self, payload, decision):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "review.sqlite3")
            with SqliteSaver.from_conn_string(db) as saver:
                graph = build_onboarding_graph(saver)
                config = {"configurable": {"thread_id": "test-" + decision}}
                paused = graph.invoke({"payload": payload}, config)
                self.assertTrue(paused.get("__interrupt__"))
                return graph.invoke(Command(resume={"decision": decision, "reviewer": "test-reviewer", "comment": "automated test"}), config)

    def test_valid_payload_approved(self):
        state = self.run_review(sample("partner_payload_valid.json"), "approve")
        self.assertEqual("APPROVED_FOR_DEMO_ONBOARDING", state["outcome"]["status"])
        self.assertTrue(state["outcome"]["accepted"])

    def test_invalid_payload_approval_does_not_bypass_validation(self):
        state = self.run_review(sample("partner_payload_invalid.json"), "approve")
        self.assertEqual("RETURNED_FOR_CORRECTION", state["outcome"]["status"])
        self.assertFalse(state["outcome"]["accepted"])

    def test_rejection_is_recorded(self):
        state = self.run_review(sample("partner_payload_valid.json"), "reject")
        self.assertEqual("REJECTED_BY_REVIEWER", state["outcome"]["status"])
        self.assertFalse(state["outcome"]["accepted"])

    def test_pending_review_survives_checkpointer_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "durable-review.sqlite3")
            config = {"configurable": {"thread_id": "restart-proof-001"}}
            with SqliteSaver.from_conn_string(db) as first_saver:
                first_graph = build_onboarding_graph(first_saver)
                paused = first_graph.invoke({"payload": sample("partner_payload_valid.json")}, config)
                self.assertTrue(paused.get("__interrupt__"))
                self.assertTrue(Path(db).exists())
            # A new saver and graph instance simulate a separate process after restart.
            with SqliteSaver.from_conn_string(db) as second_saver:
                second_graph = build_onboarding_graph(second_saver)
                snapshot = second_graph.get_state(config)
                self.assertTrue(snapshot.next)
                resumed = second_graph.invoke(Command(resume={"decision": "approve", "reviewer": "restart-reviewer", "comment": "resumed after restart"}), config)
                self.assertEqual("APPROVED_FOR_DEMO_ONBOARDING", resumed["outcome"]["status"])
                self.assertEqual("restart-reviewer", resumed["outcome"]["reviewer"])


if __name__ == "__main__":
    unittest.main()
