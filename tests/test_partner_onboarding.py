import json
import tempfile
import unittest
import os
from pathlib import Path

os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from partner_onboarding.workflow import (
    build_onboarding_graph,
    retrieve_policies,
    validate_payload,
)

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
        self.assertTrue(
            {"REFERENCE_INVALID", "DATETIME_INVALID", "CODING_INCOMPLETE"}.issubset(
                codes
            )
        )

    def test_missing_required_field(self):
        payload = sample("partner_payload_valid.json")
        del payload["submission_id"]
        self.assertIn(
            "REQUIRED_FIELD_MISSING",
            {x["code"] for x in validate_payload(payload)["findings"]},
        )

    def test_unsupported_resource_type(self):
        payload = sample("partner_payload_valid.json")
        payload["resource_type"] = "MedicationRequest"
        self.assertIn(
            "RESOURCE_TYPE_UNSUPPORTED",
            {x["code"] for x in validate_payload(payload)["findings"]},
        )

    def test_non_object_payload(self):
        result = validate_payload([])
        self.assertFalse(result["valid"])
        self.assertEqual("PAYLOAD_NOT_OBJECT", result["findings"][0]["code"])

    def test_null_required_string_is_rejected(self):
        payload = sample("partner_payload_valid.json")
        payload["partner_id"] = None
        codes = {x["code"] for x in validate_payload(payload)["findings"]}
        self.assertIn("FIELD_INVALID", codes)

    def test_null_subject_is_rejected(self):
        payload = sample("partner_payload_valid.json")
        payload["subject"] = None
        result = validate_payload(payload)
        self.assertFalse(result["valid"])
        self.assertTrue(
            {"FIELD_INVALID", "REFERENCE_INVALID"}
            & {x["code"] for x in result["findings"]}
        )

    def test_subject_must_be_an_object(self):
        payload = sample("partner_payload_valid.json")
        for subject in ("Patient/SYNTH-001", ["Patient/SYNTH-001"]):
            with self.subTest(subject=subject):
                payload["subject"] = subject
                result = validate_payload(payload)
                self.assertFalse(result["valid"])
                self.assertIn("FIELD_INVALID", {x["code"] for x in result["findings"]})

    def test_null_effective_datetime_is_rejected(self):
        payload = sample("partner_payload_valid.json")
        payload["effectiveDateTime"] = None
        self.assertIn(
            "DATETIME_INVALID",
            {x["code"] for x in validate_payload(payload)["findings"]},
        )

    def test_invalid_timestamp_after_date_prefix_is_rejected(self):
        payload = sample("partner_payload_valid.json")
        payload["effectiveDateTime"] = "2026-12-01T99:99:99Z"
        self.assertIn(
            "DATETIME_INVALID",
            {x["code"] for x in validate_payload(payload)["findings"]},
        )

    def test_calendar_date_and_offset_timestamp_are_accepted(self):
        payload = sample("partner_payload_valid.json")
        for value in ("2026-12-01", "2026-12-01T09:30:00+00:00"):
            with self.subTest(value=value):
                payload["effectiveDateTime"] = value
                self.assertTrue(validate_payload(payload)["valid"])

    def test_non_extended_iso_datetimes_are_rejected(self):
        payload = sample("partner_payload_valid.json")
        for value in (
            "20261201",
            "2026-W49-1",
            "2026-335",
            "2026-12-01 09:30:00",
            "2026-02-30",
        ):
            with self.subTest(value=value):
                payload["effectiveDateTime"] = value
                self.assertIn(
                    "DATETIME_INVALID",
                    {x["code"] for x in validate_payload(payload)["findings"]},
                )

    def test_invalid_subject_references_are_rejected(self):
        payload = sample("partner_payload_valid.json")
        for reference in (
            "not-a-patient-ref",
            "Patient/../../etc/passwd",
            "Patient/",
            "https://example.test/Patient/SYNTH-001",
        ):
            with self.subTest(reference=reference):
                payload["subject"] = {"reference": reference}
                result = validate_payload(payload)
                self.assertFalse(result["valid"])
                self.assertIn(
                    "REFERENCE_INVALID",
                    {x["code"] for x in result["findings"]},
                )

    def test_integer_coding_system_or_code_is_rejected(self):
        payload = sample("partner_payload_valid.json")
        payload["code"] = {"coding": [{"system": 123, "code": 456}]}
        self.assertIn(
            "CODING_INCOMPLETE",
            {x["code"] for x in validate_payload(payload)["findings"]},
        )

    def test_empty_coding_list_is_rejected(self):
        payload = sample("partner_payload_valid.json")
        payload["code"] = {"coding": []}
        self.assertIn(
            "CODING_MISSING", {x["code"] for x in validate_payload(payload)["findings"]}
        )

    def test_non_object_coding_entry_is_rejected(self):
        payload = sample("partner_payload_valid.json")
        payload["code"] = {"coding": ["not-an-object"]}
        self.assertIn(
            "CODING_INCOMPLETE",
            {x["code"] for x in validate_payload(payload)["findings"]},
        )


class PolicyTests(unittest.TestCase):
    def test_exception_retrieval_returns_actual_cited_policy_passage(self):
        matches = retrieve_policies(
            [
                {
                    "code": "DATETIME_INVALID",
                    "field": "effectiveDateTime",
                    "message": "invalid date",
                }
            ]
        )
        self.assertTrue(matches)
        self.assertTrue(
            any("data_quality_exception_handling.md" == x["source"] for x in matches)
        )
        match = next(
            x for x in matches if x["source"] == "data_quality_exception_handling.md"
        )
        self.assertIn("invalid calendar dates", match["text"])
        self.assertIn("#", match["citation"])

    def test_clean_submission_retrieves_synthetic_data_policy(self):
        matches = retrieve_policies([])
        self.assertTrue(
            any(x["source"] == "synthetic_data_and_review.md" for x in matches)
        )

    def test_retrieval_is_ranked_by_query_terms(self):
        matches = retrieve_policies(
            [
                {
                    "code": "RESOURCE_TYPE_UNSUPPORTED",
                    "field": "resource_type",
                    "message": "unsupported resource type",
                }
            ]
        )
        self.assertEqual("data_quality_exception_handling.md", matches[0]["source"])

    def test_policy_corpus_is_cached(self):
        from partner_onboarding.workflow import (
            DEFAULT_POLICY_DIR,
            _cached_policy_sections,
        )

        first = _cached_policy_sections(DEFAULT_POLICY_DIR)
        second = _cached_policy_sections(DEFAULT_POLICY_DIR)
        self.assertIs(first, second)
        self.assertTrue(first)

    def test_policy_edit_is_visible_without_process_restart(self):
        from partner_onboarding.workflow import (
            _cached_policy_sections,
            invalidate_policy_cache,
        )

        with tempfile.TemporaryDirectory() as tmp:
            policy_dir = Path(tmp)
            path = policy_dir / "demo_policy.md"
            original = (
                "# Demo policy\n\n## Rule\nUse token coagulorxx in onboarding review.\n"
            )
            updated = (
                "# Demo policy\n\n## Rule\nUse token thrombelix in onboarding review.\n"
            )
            self.assertEqual(len(original), len(updated))
            path.write_text(original, encoding="utf-8")
            first = _cached_policy_sections(policy_dir)
            self.assertTrue(any("coagulorxx" in section["text"] for section in first))
            before = retrieve_policies(
                [{"code": "DEMO", "field": "token", "message": "coagulorxx"}],
                policy_dir=policy_dir,
            )
            self.assertTrue(any("coagulorxx" in match["text"] for match in before))

            before_stat = path.stat()
            path.write_text(updated, encoding="utf-8")
            os.utime(path, ns=(before_stat.st_atime_ns, before_stat.st_mtime_ns))
            after_stat = path.stat()
            self.assertEqual(before_stat.st_size, after_stat.st_size)
            self.assertEqual(before_stat.st_mtime_ns, after_stat.st_mtime_ns)

            second = _cached_policy_sections(policy_dir)
            self.assertIsNot(first, second)
            self.assertTrue(any("thrombelix" in section["text"] for section in second))
            self.assertFalse(any("coagulorxx" in section["text"] for section in second))
            after = retrieve_policies(
                [{"code": "DEMO", "field": "token", "message": "thrombelix"}],
                policy_dir=policy_dir,
            )
            self.assertTrue(any("thrombelix" in match["text"] for match in after))
            self.assertFalse(any("coagulorxx" in match["text"] for match in after))

            invalidate_policy_cache(policy_dir)
            third = _cached_policy_sections(policy_dir)
            self.assertIsNot(second, third)
            self.assertEqual(second, third)

    def test_zero_overlap_returns_explicit_no_relevant_policy(self):
        matches = retrieve_policies(
            [
                {
                    "code": "XYZXYZXYZ",
                    "field": "qqqqqq",
                    "message": "zzzzzzzzzzzz",
                }
            ]
        )
        self.assertEqual(1, len(matches))
        self.assertEqual(0, matches[0]["score"])
        self.assertIn("no relevant policy", matches[0]["text"].lower())
        self.assertIn("not semantic", matches[0]["text"].lower())
        self.assertEqual("NO_RELEVANT_POLICY#lexical-overlap", matches[0]["citation"])


class GraphTests(unittest.TestCase):
    def run_review(self, payload, decision):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "review.sqlite3")
            with SqliteSaver.from_conn_string(db) as saver:
                graph = build_onboarding_graph(saver)
                config = {"configurable": {"thread_id": "test-" + decision}}
                paused = graph.invoke({"payload": payload}, config)
                self.assertTrue(paused.get("__interrupt__"))
                return graph.invoke(
                    Command(
                        resume={
                            "decision": decision,
                            "reviewer": "test-reviewer",
                            "comment": "automated test",
                        }
                    ),
                    config,
                )

    def test_valid_payload_approved(self):
        state = self.run_review(sample("partner_payload_valid.json"), "approve")
        self.assertEqual("APPROVED_FOR_DEMO_ONBOARDING", state["outcome"]["status"])
        self.assertTrue(state["outcome"]["accepted"])

    def test_empty_list_payload_is_not_normalized_to_object(self):
        from partner_onboarding.workflow import validate_submission

        result = validate_submission({"payload": []})
        codes = {item["code"] for item in result["validation"]["findings"]}
        self.assertFalse(result["validation"]["valid"])
        self.assertEqual({"PAYLOAD_NOT_OBJECT"}, codes)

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
                paused = first_graph.invoke(
                    {"payload": sample("partner_payload_valid.json")}, config
                )
                self.assertTrue(paused.get("__interrupt__"))
                self.assertTrue(Path(db).exists())
            # A new saver and graph instance simulate a separate process after restart.
            with SqliteSaver.from_conn_string(db) as second_saver:
                second_graph = build_onboarding_graph(second_saver)
                snapshot = second_graph.get_state(config)
                self.assertTrue(snapshot.next)
                resumed = second_graph.invoke(
                    Command(
                        resume={
                            "decision": "approve",
                            "reviewer": "restart-reviewer",
                            "comment": "resumed after restart",
                        }
                    ),
                    config,
                )
                self.assertEqual(
                    "APPROVED_FOR_DEMO_ONBOARDING", resumed["outcome"]["status"]
                )
                self.assertEqual("restart-reviewer", resumed["outcome"]["reviewer"])


if __name__ == "__main__":
    unittest.main()
