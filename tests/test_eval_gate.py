"""Regression gate fails closed when a mandatory metric is missing or null."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from evals.harness import OPTIONAL_METRICS, gate

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = {
    key: value
    for key, value in json.loads(
        (ROOT / "evals" / "thresholds.json").read_text(encoding="utf-8")
    ).items()
    if not key.startswith("_")
}


def _card(**overall) -> dict:
    return {"overall": overall, "by_category": {}, "rows": []}


class EvalGateTests(unittest.TestCase):
    def test_workflow_passes_when_mandatory_metrics_meet_floors(self):
        problems = gate(
            _card(
                correctness=0.80,
                citation_validity=0.90,
                refusal_correctness=1.0,
                tool_selection=0.95,
                route_correctness=1.0,
            ),
            THRESHOLDS["workflow"],
            system="workflow",
        )
        self.assertEqual([], problems)

    def test_missing_mandatory_metric_fails(self):
        problems = gate(
            _card(
                correctness=0.80,
                refusal_correctness=1.0,
                tool_selection=0.95,
                route_correctness=1.0,
            ),
            THRESHOLDS["workflow"],
            system="workflow",
        )
        self.assertIn("citation_validity=missing", problems)

    def test_null_mandatory_metric_fails(self):
        problems = gate(
            _card(
                correctness=None,
                citation_validity=0.90,
                refusal_correctness=1.0,
                tool_selection=0.95,
            ),
            THRESHOLDS["agent"],
            system="agent",
        )
        self.assertIn("correctness=missing", problems)

    def test_below_floor_still_fails(self):
        problems = gate(
            _card(correctness=0.50, citation_validity=0.90, refusal_correctness=1.0),
            THRESHOLDS["rag"],
            system="rag",
        )
        self.assertTrue(
            any(item.startswith("correctness=") and "<" in item for item in problems)
        )

    def test_rag_requires_citation_validity_threshold(self):
        self.assertIn("citation_validity", THRESHOLDS["rag"])
        self.assertGreaterEqual(THRESHOLDS["rag"]["citation_validity"], 0.85)

    def test_rag_missing_citation_validity_fails(self):
        problems = gate(
            _card(correctness=0.80, refusal_correctness=1.0),
            THRESHOLDS["rag"],
            system="rag",
        )
        self.assertIn("citation_validity=missing", problems)

    def test_rag_citation_validity_below_floor_fails(self):
        problems = gate(
            _card(correctness=0.80, citation_validity=0.50, refusal_correctness=1.0),
            THRESHOLDS["rag"],
            system="rag",
        )
        self.assertTrue(
            any(
                item.startswith("citation_validity=") and "<" in item
                for item in problems
            )
        )

    def test_rag_passes_when_citation_validity_meets_floor(self):
        problems = gate(
            _card(correctness=0.80, citation_validity=0.90, refusal_correctness=1.0),
            THRESHOLDS["rag"],
            system="rag",
        )
        self.assertEqual([], problems)

    def test_optional_rag_tool_metric_may_be_absent(self):
        thresholds = {**THRESHOLDS["rag"], "tool_selection": 0.90}
        problems = gate(
            _card(correctness=0.80, citation_validity=0.90, refusal_correctness=1.0),
            thresholds,
            system="rag",
        )
        self.assertEqual([], problems)
        self.assertIn("tool_selection", OPTIONAL_METRICS["rag"])

    def test_agent_route_correctness_is_optional_when_thresholded(self):
        thresholds = {**THRESHOLDS["agent"], "route_correctness": 0.95}
        problems = gate(
            _card(
                correctness=0.80,
                citation_validity=0.90,
                refusal_correctness=1.0,
                tool_selection=0.95,
            ),
            thresholds,
            system="agent",
        )
        self.assertEqual([], problems)

    def test_unknown_system_treats_thresholded_metrics_as_mandatory(self):
        problems = gate(
            _card(correctness=0.80), {"correctness": 0.70, "citation_validity": 0.85}
        )
        self.assertIn("citation_validity=missing", problems)


if __name__ == "__main__":
    unittest.main()
