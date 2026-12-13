import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from chart_qa_graph import (
    _scoped_patient_id,
    host_patient_id,
    lookup_structured_record,
    make_search_tool,
    resolve_session_patient,
)
from utils.retrieval import IMPROVED_V1


def _runtime(patient_id=None):
    context = None if patient_id is None else {"patient_id": patient_id}
    return SimpleNamespace(context=context)


class ScopedPatientIdTests(unittest.TestCase):
    def test_bind_uses_session_id_not_tool_argument(self):
        pid, err = _scoped_patient_id(_runtime("NH-1042"), "NH-1028", bind_patient=True)
        self.assertIsNone(err)
        self.assertEqual("NH-1042", pid)

    def test_bind_fails_closed_when_session_id_absent(self):
        pid, err = _scoped_patient_id(_runtime(None), "NH-1028", bind_patient=True)
        self.assertIsNone(pid)
        self.assertIn("no host session patient ID", err)
        self.assertIn("Refusing", err)

    def test_bind_fails_closed_on_blank_session_id(self):
        pid, err = _scoped_patient_id(_runtime("  "), "NH-1028", bind_patient=True)
        self.assertIsNone(pid)
        self.assertIn("Refusing", err)

    def test_unbound_allows_tool_argument(self):
        pid, err = _scoped_patient_id(_runtime(None), "NH-1028", bind_patient=False)
        self.assertIsNone(err)
        self.assertEqual("NH-1028", pid)


class ToolBindingTests(unittest.TestCase):
    def test_search_fails_closed_without_session_patient(self):
        search = make_search_tool(IMPROVED_V1)
        out = search.func("current anticoagulant", patient_id="NH-1028", runtime=_runtime(None))
        self.assertIn("Refusing to query another chart", out)

    def test_search_binds_to_session_patient_not_tool_argument(self):
        search = make_search_tool(IMPROVED_V1)
        with patch("chart_qa_graph.retrieve", return_value=[]) as retrieve:
            with patch("chart_qa_graph.format_docs", return_value="ok"):
                out = search.func("anticoagulant", patient_id="NH-1028", runtime=_runtime("NH-1042"))
        self.assertEqual("ok", out)
        self.assertEqual("NH-1042", retrieve.call_args.args[1])
        retrieve.assert_called_once()

    def test_lookup_fails_closed_without_session_patient(self):
        out = lookup_structured_record.func(
            "NH-1028", "MedicationStatement", contains="Thrombelix", runtime=_runtime(None)
        )
        self.assertIn("Refusing to query another chart", out)

    def test_lookup_uses_session_patient_not_tool_argument(self):
        out = lookup_structured_record.func(
            "NH-1028", "MedicationStatement", contains="Thrombelix", runtime=_runtime("NH-1042")
        )
        self.assertIn("NH-1042", out)
        self.assertIn("Thrombelix", out)
        self.assertNotIn("Refusing", out)

    def test_lookup_does_not_return_another_patients_record(self):
        out = lookup_structured_record.func(
            "NH-1042", "MedicationStatement", contains="Thrombelix", runtime=_runtime("NH-1028")
        )
        self.assertIn("No MedicationStatement entries for NH-1028", out)
        self.assertNotIn("fhir/NH-1042", out)
        self.assertNotIn("[source:", out)


class SessionIdentityTests(unittest.TestCase):
    def test_host_runtime_wins_over_graph_input(self):
        pid = resolve_session_patient(runtime=_runtime("NH-1042"), graph_patient_id="NH-1028")
        self.assertEqual("NH-1042", pid)

    def test_host_configurable_wins_over_graph_input(self):
        pid = resolve_session_patient(
            config={"configurable": {"patient_id": "NH-1042"}},
            graph_patient_id="NH-1028",
        )
        self.assertEqual("NH-1042", pid)

    def test_graph_input_is_demo_standin_when_allowed(self):
        with patch.dict(os.environ, {"LABS_TRUST_GRAPH_PATIENT_INPUT": "1"}):
            self.assertEqual("NH-1042", resolve_session_patient(graph_patient_id="NH-1042"))

    def test_graph_input_is_not_identity_when_host_slot_required(self):
        with patch.dict(os.environ, {"LABS_TRUST_GRAPH_PATIENT_INPUT": "0"}):
            self.assertIsNone(resolve_session_patient(graph_patient_id="NH-1042"))
            self.assertEqual(
                "NH-1042",
                resolve_session_patient(
                    config={"configurable": {"patient_id": "NH-1042"}},
                    graph_patient_id="NH-1028",
                ),
            )

    def test_host_patient_id_ignores_graph_input(self):
        self.assertIsNone(host_patient_id(config={"configurable": {"thread_id": "t"}}))
        self.assertEqual("NH-1042", host_patient_id(config={"configurable": {"patient_id": "NH-1042"}}))


class WorkflowSessionTests(unittest.TestCase):
    def test_workflow_binds_host_config_not_graph_input(self):
        from langchain_core.messages import AIMessage
        from langgraph.checkpoint.memory import InMemorySaver

        from chart_qa_graph import ChartAnswer, Intent, build_workflow

        seen: dict = {}

        class StubModel:
            def with_structured_output(self, schema):
                class Router:
                    def invoke(self, msgs):
                        return Intent(intent="chart_question", reason="stub")

                return Router()

        class StubAgent:
            def invoke(self, payload, context=None, config=None):
                seen["context"] = context
                return {
                    "messages": [AIMessage(content="stub")],
                    "structured_response": ChartAnswer(
                        disposition="answered",
                        answer="ok",
                        citations=[],
                        safety_event=False,
                    ),
                }

        with patch.dict(os.environ, {"LABS_TRUST_GRAPH_PATIENT_INPUT": "0"}):
            graph = build_workflow(agent=StubAgent(), model=StubModel(), checkpointer=InMemorySaver())
            graph.invoke(
                {"question": "current anticoagulant?", "patient_id": "NH-1028"},
                {"configurable": {"thread_id": "host-slot", "patient_id": "NH-1042"}},
            )
        self.assertEqual({"patient_id": "NH-1042"}, seen["context"])


if __name__ == "__main__":
    unittest.main()
