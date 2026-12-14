"""Safety-event filing must use the session patient, not a model-supplied chart ID."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from chart_qa_graph import (
    MISSING_SAFETY_SESSION_PATIENT,
    SAFETY_EVENT_LOG,
    file_safety_event,
    with_entry_masking,
)


def _runtime(patient_id=None):
    context = None if patient_id is None else {"patient_id": patient_id}
    return SimpleNamespace(context=context)


class SafetyEventBindingTests(unittest.TestCase):
    def setUp(self):
        SAFETY_EVENT_LOG.clear()

    def tearDown(self):
        SAFETY_EVENT_LOG.clear()

    def test_runtime_session_wins_over_conflicting_model_patient_id(self):
        receipt = file_safety_event.func(
            event_type="possible patient-safety event",
            summary="demo",
            source_doc_id="NH-1042-05-nursing-note",
            patient_id="NH-1028",
            runtime=_runtime("NH-1042"),
        )
        self.assertIn("Filed synthetic safety event", receipt)
        self.assertIn("NH-1042", receipt)
        self.assertEqual(1, len(SAFETY_EVENT_LOG))
        self.assertEqual("NH-1042", SAFETY_EVENT_LOG[0]["patient_id"])
        self.assertNotEqual("NH-1028", SAFETY_EVENT_LOG[0]["patient_id"])

    def test_runtime_without_session_patient_refuses_to_file(self):
        receipt = file_safety_event.func(
            event_type="possible patient-safety event",
            summary="demo",
            source_doc_id="NH-1042-05-nursing-note",
            patient_id="NH-1028",
            runtime=_runtime(None),
        )
        self.assertEqual(MISSING_SAFETY_SESSION_PATIENT, receipt)
        self.assertEqual([], SAFETY_EVENT_LOG)

    def test_runtime_rejects_invalid_session_patient(self):
        receipt = file_safety_event.func(
            event_type="possible patient-safety event",
            summary="demo",
            source_doc_id="NH-1042-05-nursing-note",
            patient_id="NH-1042",
            runtime=_runtime("../patients"),
        )
        self.assertEqual(MISSING_SAFETY_SESSION_PATIENT, receipt)
        self.assertEqual([], SAFETY_EVENT_LOG)

    def test_direct_invoke_without_runtime_still_files_roster_patient(self):
        receipt = file_safety_event.invoke(
            {
                "patient_id": "NH-1004",
                "event_type": "possible patient-safety event",
                "summary": "demo",
                "source_doc_id": "NH-1004-04-nursing-note",
            }
        )
        self.assertIn("Filed synthetic", receipt)
        self.assertEqual(1, len(SAFETY_EVENT_LOG))
        self.assertEqual("NH-1004", SAFETY_EVENT_LOG[0]["patient_id"])


class EntryMaskingSessionContextTests(unittest.TestCase):
    def test_wrapper_injects_resolved_session_patient_into_inner_context(self):
        class AgentState(TypedDict, total=False):
            messages: list
            patient_id: str | None

        seen: dict = {}

        def inner(state: AgentState, runtime=None) -> dict:
            seen["context"] = getattr(runtime, "context", None)
            return {}

        builder = StateGraph(AgentState)
        builder.add_node("inner", inner)
        builder.add_edge(START, "inner")
        builder.add_edge("inner", END)
        wrapped = with_entry_masking(builder.compile(), name="chart_qa_deep_agent")
        wrapped.invoke(
            {
                "messages": [{"role": "user", "content": "file the safety event"}],
                "patient_id": "NH-1042",
            },
            {"configurable": {"thread_id": "deep-session-context"}},
            context={"patient_id": "NH-1042"},
        )
        context = seen["context"]
        patient_id = (
            context.get("patient_id")
            if isinstance(context, dict)
            else getattr(context, "patient_id", None)
        )
        self.assertEqual("NH-1042", patient_id)

    def test_wrapper_host_context_wins_over_graph_patient_id(self):
        class AgentState(TypedDict, total=False):
            messages: list
            patient_id: str | None

        seen: dict = {}

        def inner(state: AgentState, runtime=None) -> dict:
            seen["context"] = getattr(runtime, "context", None)
            return {}

        builder = StateGraph(AgentState)
        builder.add_node("inner", inner)
        builder.add_edge(START, "inner")
        builder.add_edge("inner", END)
        wrapped = with_entry_masking(builder.compile(), name="chart_qa_agent_hitl")
        wrapped.invoke(
            {
                "messages": [{"role": "user", "content": "file the safety event"}],
                "patient_id": "NH-1028",
            },
            {"configurable": {"thread_id": "hitl-host-context"}},
            context={"patient_id": "NH-1042"},
        )
        context = seen["context"]
        patient_id = (
            context.get("patient_id")
            if isinstance(context, dict)
            else getattr(context, "patient_id", None)
        )
        self.assertEqual("NH-1042", patient_id)
        self.assertNotEqual("NH-1028", patient_id)


if __name__ == "__main__":
    unittest.main()
