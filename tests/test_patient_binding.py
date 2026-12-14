import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.tools.structured import StructuredTool

from chart_qa_graph import (
    MISSING_SESSION_PATIENT,
    _scoped_patient_id,
    build_rag_graph,
    host_patient_id,
    lookup_structured_record,
    make_search_tool,
    rag_retrieve,
    resolve_session_patient,
    with_entry_masking,
)
from utils.retrieval import IMPROVED_V1, retrieve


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
        out = search.func(
            "current anticoagulant", patient_id="NH-1028", runtime=_runtime(None)
        )
        self.assertIn("Refusing to query another chart", out)

    def test_search_binds_to_session_patient_not_tool_argument(self):
        search = make_search_tool(IMPROVED_V1)
        with patch("chart_qa_graph.retrieve", return_value=[]) as retrieve:
            with patch("chart_qa_graph.format_docs", return_value="ok"):
                out = search.func(
                    "anticoagulant", patient_id="NH-1028", runtime=_runtime("NH-1042")
                )
        self.assertEqual("ok", out)
        self.assertEqual("NH-1042", retrieve.call_args.args[1])
        retrieve.assert_called_once()

    def test_lookup_fails_closed_without_session_patient(self):
        out = lookup_structured_record.func(
            "NH-1028",
            "MedicationStatement",
            contains="Thrombelix",
            runtime=_runtime(None),
        )
        self.assertIn("Refusing to query another chart", out)

    def test_lookup_uses_session_patient_not_tool_argument(self):
        out = lookup_structured_record.func(
            "NH-1028",
            "MedicationStatement",
            contains="Thrombelix",
            runtime=_runtime("NH-1042"),
        )
        self.assertIn("NH-1042", out)
        self.assertIn("Thrombelix", out)
        self.assertNotIn("Refusing", out)

    def test_lookup_does_not_return_another_patients_record(self):
        out = lookup_structured_record.func(
            "NH-1042",
            "MedicationStatement",
            contains="Thrombelix",
            runtime=_runtime("NH-1028"),
        )
        self.assertIn("No MedicationStatement entries for NH-1028", out)
        self.assertNotIn("fhir/NH-1042", out)
        self.assertNotIn("[source:", out)


class SessionIdentityTests(unittest.TestCase):
    def test_host_runtime_wins_over_graph_input(self):
        pid = resolve_session_patient(
            runtime=_runtime("NH-1042"), graph_patient_id="NH-1028"
        )
        self.assertEqual("NH-1042", pid)

    def test_host_context_wins_over_graph_input(self):
        pid = resolve_session_patient(
            runtime=_runtime("NH-1042"),
            config={"configurable": {"patient_id": "NH-1028"}},
            graph_patient_id="NH-1028",
        )
        self.assertEqual("NH-1042", pid)

    def test_configurable_patient_id_is_not_host_identity(self):
        pid = resolve_session_patient(
            config={"configurable": {"patient_id": "NH-1042"}},
            graph_patient_id="NH-1028",
        )
        self.assertEqual("NH-1028", pid)

    def test_graph_input_is_demo_standin_when_allowed(self):
        with patch.dict(os.environ, {"LABS_TRUST_GRAPH_PATIENT_INPUT": "1"}):
            self.assertEqual(
                "NH-1042", resolve_session_patient(graph_patient_id="NH-1042")
            )

    def test_graph_input_is_not_identity_when_host_slot_required(self):
        with patch.dict(os.environ, {"LABS_TRUST_GRAPH_PATIENT_INPUT": "0"}):
            self.assertIsNone(resolve_session_patient(graph_patient_id="NH-1042"))
            self.assertIsNone(
                resolve_session_patient(
                    config={"configurable": {"patient_id": "NH-1042"}},
                    graph_patient_id="NH-1028",
                )
            )
            self.assertEqual(
                "NH-1042",
                resolve_session_patient(
                    runtime=_runtime("NH-1042"),
                    config={"configurable": {"patient_id": "NH-1028"}},
                    graph_patient_id="NH-1028",
                ),
            )

    def test_host_patient_id_ignores_graph_input_and_configurable(self):
        self.assertIsNone(host_patient_id(config={"configurable": {"thread_id": "t"}}))
        self.assertIsNone(
            host_patient_id(config={"configurable": {"patient_id": "NH-1042"}})
        )
        self.assertEqual("NH-1042", host_patient_id(runtime=_runtime("NH-1042")))


class WorkflowSessionTests(unittest.TestCase):
    def setUp(self):
        from chart_qa_graph import SAFETY_EVENT_LOG

        SAFETY_EVENT_LOG.clear()

    def tearDown(self):
        from chart_qa_graph import SAFETY_EVENT_LOG

        SAFETY_EVENT_LOG.clear()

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
            graph = build_workflow(
                agent=StubAgent(), model=StubModel(), checkpointer=InMemorySaver()
            )
            graph.invoke(
                {"question": "current anticoagulant?", "patient_id": "NH-1028"},
                {"configurable": {"thread_id": "host-slot", "patient_id": "NH-1028"}},
                context={"patient_id": "NH-1042"},
            )
        self.assertEqual({"patient_id": "NH-1042"}, seen["context"])

    def test_filed_safety_event_uses_host_patient_not_graph_input(self):
        from langchain_core.messages import AIMessage
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.types import Command

        from chart_qa_graph import (
            SAFETY_EVENT_LOG,
            ChartAnswer,
            Citation,
            Intent,
            build_workflow,
        )

        class StubModel:
            def with_structured_output(self, schema):
                class Router:
                    def invoke(self, msgs):
                        return Intent(intent="chart_question", reason="stub")

                return Router()

        class StubAgent:
            def invoke(self, payload, context=None, config=None):
                return {
                    "messages": [AIMessage(content="stub")],
                    "structured_response": ChartAnswer(
                        disposition="safety_event_flagged",
                        answer="Possible safety event on the host-bound chart.",
                        citations=[
                            Citation(
                                doc_id="NH-1042-05-nursing-note",
                                section="header",
                                quote="demo",
                            )
                        ],
                        safety_event=True,
                        safety_event_summary="Possible safety event documented for NH-1042.",
                    ),
                }

        graph = build_workflow(
            agent=StubAgent(), model=StubModel(), checkpointer=InMemorySaver()
        )
        config = {
            "configurable": {"thread_id": "host-file-event", "patient_id": "NH-1028"}
        }
        paused = graph.invoke(
            {
                "question": "Were there medication administration problems?",
                "patient_id": "NH-1028",
            },
            config,
            context={"patient_id": "NH-1042"},
        )
        self.assertTrue(paused.get("__interrupt__"))
        payload = paused["__interrupt__"][0].value
        self.assertEqual("NH-1042", payload["patient_id"])
        done = graph.invoke(
            Command(resume={"type": "approve"}),
            config,
            context={"patient_id": "NH-1042"},
        )
        self.assertIn("file_event", done["path"])
        self.assertEqual(1, len(SAFETY_EVENT_LOG))
        self.assertEqual("NH-1042", SAFETY_EVENT_LOG[0]["patient_id"])
        self.assertNotEqual("NH-1028", SAFETY_EVENT_LOG[0]["patient_id"])

    def test_filed_safety_event_keeps_host_context_when_graph_patient_is_absent(self):
        from langchain_core.messages import AIMessage
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.types import Command

        from chart_qa_graph import (
            SAFETY_EVENT_LOG,
            ChartAnswer,
            Citation,
            Intent,
            build_workflow,
        )

        class StubModel:
            def with_structured_output(self, schema):
                class Router:
                    def invoke(self, msgs):
                        return Intent(intent="chart_question", reason="stub")

                return Router()

        class StubAgent:
            def invoke(self, payload, context=None, config=None):
                return {
                    "messages": [AIMessage(content="stub")],
                    "structured_response": ChartAnswer(
                        disposition="safety_event_flagged",
                        answer="Possible safety event on the host-bound chart.",
                        citations=[
                            Citation(
                                doc_id="NH-1042-05-nursing-note",
                                section="header",
                                quote="demo",
                            )
                        ],
                        safety_event=True,
                        safety_event_summary="Possible safety event documented for NH-1042.",
                    ),
                }

        with patch.dict(os.environ, {"LABS_TRUST_GRAPH_PATIENT_INPUT": "0"}):
            graph = build_workflow(
                agent=StubAgent(), model=StubModel(), checkpointer=InMemorySaver()
            )
            config = {"configurable": {"thread_id": "host-context-only"}}
            paused = graph.invoke(
                {
                    "question": "Were there medication administration problems?",
                    "patient_id": None,
                },
                config,
                context={"patient_id": "NH-1042"},
            )
            self.assertTrue(paused.get("__interrupt__"))
            self.assertEqual("NH-1042", paused["__interrupt__"][0].value["patient_id"])
            self.assertEqual("NH-1042", paused.get("session_patient_id"))
            done = graph.invoke(
                Command(resume={"type": "approve"}),
                config,
                context={"patient_id": "NH-1042"},
            )
        self.assertIn("file_event", done["path"])
        self.assertEqual("NH-1042", done.get("session_patient_id"))
        self.assertEqual(1, len(SAFETY_EVENT_LOG))
        self.assertEqual("NH-1042", SAFETY_EVENT_LOG[0]["patient_id"])
        self.assertNotEqual("unknown", SAFETY_EVENT_LOG[0]["patient_id"])


class MissingSessionPatientTests(unittest.TestCase):
    def test_rag_retrieve_rejects_missing_bound_patient(self):
        with self.assertRaises(ValueError) as raised:
            rag_retrieve("current anticoagulant?", None)
        self.assertIn("session patient ID", str(raised.exception))

    def test_bound_retrieve_returns_no_corpus_without_patient(self):
        self.assertEqual([], retrieve("current anticoagulant?", None, IMPROVED_V1))

    def test_rag_graph_does_not_retrieve_without_session_patient(self):
        class StubModel:
            def with_structured_output(self, schema):
                raise AssertionError(
                    "generation must not run without a session patient"
                )

        with patch.dict(os.environ, {"LABS_TRUST_GRAPH_PATIENT_INPUT": "0"}):
            with patch("chart_qa_graph.rag_retrieve") as retrieve_fn:
                graph = build_rag_graph(model=StubModel())
                out = graph.invoke(
                    {"question": "current anticoagulant?", "patient_id": "NH-1042"},
                    {"configurable": {"thread_id": "rag-no-host"}},
                )
        retrieve_fn.assert_not_called()
        self.assertEqual([], out.get("contexts"))
        self.assertEqual("declined_clinical_decision", out["answer"]["disposition"])
        self.assertIn("session patient ID", out["answer"]["answer"])

    def test_workflow_does_not_call_agent_without_session_patient(self):
        from langgraph.checkpoint.memory import InMemorySaver

        from chart_qa_graph import Intent, build_workflow

        class StubModel:
            def with_structured_output(self, schema):
                class Router:
                    def invoke(self, msgs):
                        return Intent(intent="chart_question", reason="stub")

                return Router()

        class StubAgent:
            def invoke(self, payload, context=None, config=None):
                raise AssertionError(
                    "agent retrieval must not run without a session patient"
                )

        with patch.dict(os.environ, {"LABS_TRUST_GRAPH_PATIENT_INPUT": "0"}):
            graph = build_workflow(
                agent=StubAgent(), model=StubModel(), checkpointer=InMemorySaver()
            )
            out = graph.invoke(
                {"question": "current anticoagulant?", "patient_id": "NH-1042"},
                {"configurable": {"thread_id": "wf-no-host"}},
            )
        self.assertEqual("declined_clinical_decision", out["answer"]["disposition"])
        self.assertEqual(MISSING_SESSION_PATIENT, out["answer"]["answer"])
        self.assertEqual([], out.get("contexts"))

    def test_agent_wrapper_does_not_run_inner_graph_without_session_patient(self):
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

        with patch.dict(os.environ, {"LABS_TRUST_GRAPH_PATIENT_INPUT": "0"}):
            out = wrapped.invoke(
                {"messages": [{"role": "user", "content": "current anticoagulant?"}]},
                {"configurable": {"thread_id": "agent-no-host"}},
            )
        self.assertFalse(seen["ran"])
        last = out["messages"][-1]
        content = last.content if hasattr(last, "content") else last["content"]
        self.assertIn("session patient ID", content)

    def test_agent_wrapper_propagates_graph_input_fallback_into_nested_context(self):
        from langgraph.graph import END, START, StateGraph
        from typing_extensions import TypedDict

        class AgentState(TypedDict, total=False):
            messages: list
            patient_id: str | None

        seen: dict = {}

        def inner(state: AgentState, runtime=None) -> dict:
            seen["ran"] = True
            seen["context"] = getattr(runtime, "context", None)
            tool = lookup_structured_record
            assert isinstance(tool, StructuredTool)
            assert tool.func is not None
            seen["tool"] = tool.func(
                "NH-1028",
                "MedicationStatement",
                contains="Thrombelix",
                runtime=runtime,
            )
            return {}

        builder = StateGraph(AgentState)
        builder.add_node("inner", inner)
        builder.add_edge(START, "inner")
        builder.add_edge("inner", END)
        wrapped = with_entry_masking(builder.compile(), name="chart_qa_agent")

        with patch.dict(os.environ, {"LABS_TRUST_GRAPH_PATIENT_INPUT": "1"}):
            out = wrapped.invoke(
                {
                    "messages": [{"role": "user", "content": "current anticoagulant?"}],
                    "patient_id": "NH-1042",
                },
                {"configurable": {"thread_id": "agent-graph-fallback"}},
            )

        self.assertTrue(seen.get("ran"))
        context = seen.get("context")
        patient_id = (
            context.get("patient_id")
            if isinstance(context, dict)
            else getattr(context, "patient_id", None)
        )
        self.assertEqual("NH-1042", patient_id)
        tool_out = seen.get("tool") or ""
        self.assertIn("NH-1042", tool_out)
        self.assertIn("Thrombelix", tool_out)
        self.assertNotIn("Refusing", tool_out)
        self.assertNotIn("fhir/NH-1028", tool_out)
        self.assertTrue(out.get("messages"))


if __name__ == "__main__":
    unittest.main()
