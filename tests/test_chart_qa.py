"""Deterministic chart-Q&A tests: graph contract, entry masking, safety-event HITL.

These tests do not call Ollama, Chroma, or module-level Studio graphs. They compile
`build_workflow` / `build_rag_graph` with stub models and inspect `langgraph.json`.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, TypedDict, cast
from unittest.mock import patch

os.environ.setdefault("LANGSMITH_TRACING", "false")
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from pydantic import ValidationError
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from chart_qa_graph import (
    SAFETY_EVENT_LOG,
    ChartAnswer,
    Citation,
    Intent,
    invoke_chart_agent,
    invoke_structured,
    recover_structured,
    _rag_answer_traced,
    build_rag_graph,
    build_workflow,
    file_safety_event,
    mask_phi,
    rag_answer,
    with_entry_masking,
)
from utils.phi import NON_TEXT_INPUT_REJECTED, NonTextInputRejected

ROOT = Path(__file__).resolve().parents[1]
PHI_QUESTION = (
    "Pt Walter Ingersoll, DOB 11/02/1948 (chart NH-1042): current anticoagulant?"
)


def _start_targets(compiled) -> list[str]:
    return sorted(
        {
            e.target
            for e in compiled.get_graph().edges
            if e.source in {"__start__", "start"}
        }
    )


class StubModel:
    """Structured-output stub: classify only. Never contacts a model server."""

    def __init__(self, intent: str = "chart_question"):
        self.intent = intent
        self.classify_inputs: list = []

    def with_structured_output(self, schema):
        parent = self

        class Router:
            def invoke(self, msgs):
                parent.classify_inputs.append(msgs)
                return Intent(intent=parent.intent, reason="stub")

        return Router()


class StubAgent:
    def __init__(self, answer: ChartAnswer):
        self.answer = answer
        self.context = None

    def invoke(self, payload, context=None, **kwargs):
        self.context = context
        return {
            "messages": [AIMessage(content="stub")],
            "structured_response": self.answer,
        }


def _safety_answer() -> ChartAnswer:
    return ChartAnswer(
        disposition="safety_event_flagged",
        answer="Nephravant 80 mg was given instead of 40 mg.",
        citations=[
            Citation(
                doc_id="NH-1004-04-nursing-note", section="header", quote="80 mg given"
            )
        ],
        safety_event=True,
        safety_event_summary="Nephravant 80 mg given instead of 40 mg on 2025-05-06.",
    )


class ExposedGraphContractTests(unittest.TestCase):
    def test_langgraph_json_registers_four_chart_graphs(self):
        cfg = json.loads((ROOT / "langgraph.json").read_text(encoding="utf-8"))[
            "graphs"
        ]
        self.assertEqual(
            {
                "chart_qa_rag": "./chart_qa_graph.py:rag_graph",
                "chart_qa_agent": "./chart_qa_graph.py:agent_graph",
                "chart_qa_workflow": "./chart_qa_graph.py:workflow_graph",
                "chart_qa_deep_agent": "./chart_qa_graph.py:deep_graph",
            },
            cfg,
        )

    def test_importing_chart_module_does_not_eagerly_build_studio_graphs(self):
        import chart_qa_graph as g

        self.assertFalse(g._STUDIO_GRAPHS)
        for name in ("rag_graph", "agent_graph", "workflow_graph", "deep_graph"):
            export = g.__dict__[name]
            self.assertTrue(callable(export))
            self.assertEqual(name, export._key)

    def test_rag_graph_starts_at_mask_phi(self):
        compiled = build_rag_graph(model=StubModel())
        self.assertIn("mask_phi", compiled.get_graph().nodes)
        self.assertEqual(["mask_phi"], _start_targets(compiled))

    def test_workflow_starts_at_mask_phi(self):
        compiled = build_workflow(
            agent=StubAgent(_safety_answer()),
            model=StubModel(),
            checkpointer=InMemorySaver(),
        )
        self.assertIn("mask_phi", compiled.get_graph().nodes)
        self.assertEqual(["mask_phi"], _start_targets(compiled))
        for node in (
            "classify",
            "refuse",
            "emergency",
            "answer",
            "human_review",
            "file_event",
        ):
            self.assertIn(node, compiled.get_graph().nodes)

    def test_entry_wrapper_puts_mask_phi_in_front(self):
        class WrapState(TypedDict, total=False):
            question: str
            patient_id: str | None
            masked: list[str]

        seen: dict = {}

        def capture(state: WrapState) -> dict:
            seen["question"] = state.get("question")
            return {}

        inner = StateGraph(WrapState)
        inner.add_node("inner", capture)
        inner.add_edge(START, "inner")
        inner.add_edge("inner", END)
        wrapped = with_entry_masking(inner.compile(), name="chart_qa_agent")
        self.assertEqual(["mask_phi"], _start_targets(wrapped))
        out = wrapped.invoke({"question": PHI_QUESTION, "patient_id": "NH-1042"})
        self.assertNotIn("Ingersoll", seen["question"])
        self.assertIn("[NAME]", seen["question"])
        self.assertIn("[DOB]", seen["question"])
        self.assertIn("NH-1042", seen["question"])
        self.assertIn("name", out["masked"])


class WorkflowMaskingTests(unittest.TestCase):
    def test_mask_phi_runs_before_classify(self):
        model = StubModel(intent="clinical_decision")
        graph = build_workflow(
            agent=StubAgent(_safety_answer()), model=model, checkpointer=InMemorySaver()
        )
        state = graph.invoke(
            {"question": PHI_QUESTION, "patient_id": "NH-1042"},
            {"configurable": {"thread_id": "mask-before-classify"}},
        )
        self.assertIn("mask_phi", state["path"])
        self.assertEqual("refuse", state["path"][-1])
        self.assertNotIn("Ingersoll", state["question"])
        self.assertIn("[NAME]", state["question"])
        self.assertIn("NH-1042", state["question"])
        user_text = str(model.classify_inputs[0])
        self.assertNotIn("Ingersoll", user_text)
        self.assertIn("[NAME]", user_text)

    def test_shared_mask_phi_keeps_record_key(self):
        out = mask_phi({"question": PHI_QUESTION})
        self.assertIn("NH-1042", out["question"])
        self.assertNotIn("Ingersoll", out["question"])

    def test_markdown_citation_schema_requires_section(self):
        Citation(
            doc_id="NH-1042-01-medication-list",
            section="reconciliation-summary",
            quote="weekly pill organizer",
        )
        with self.assertRaises(ValidationError):
            Citation(
                doc_id="NH-1042-01-medication-list",
                section="",
                quote="weekly pill organizer",
            )
        Citation(
            doc_id="fhir/NH-1042.json#ms-2",
            section="",
            quote="2.5 mg by mouth twice daily",
        )

    def test_workflow_rejects_image_content_in_question_before_classify(self):
        model = StubModel(intent="chart_question")
        graph = build_workflow(
            agent=StubAgent(_safety_answer()), model=model, checkpointer=InMemorySaver()
        )
        with self.assertRaises(NonTextInputRejected) as raised:
            graph.invoke(
                {
                    "question": [
                        {
                            "type": "text",
                            "text": "Pt Walter Ingersoll: current anticoagulant?",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.invalid/chart.png"},
                        },
                    ],
                    "patient_id": "NH-1042",
                },
                {"configurable": {"thread_id": "reject-question-image"}},
            )
        self.assertEqual(NON_TEXT_INPUT_REJECTED, str(raised.exception))
        self.assertEqual([], model.classify_inputs)

    def test_rag_graph_rejects_non_string_question(self):
        graph = build_rag_graph(model=StubModel())
        with self.assertRaises(NonTextInputRejected):
            graph.invoke(
                {
                    "question": [
                        {"type": "text", "text": "current anticoagulant for NH-1042"},
                    ],
                    "patient_id": "NH-1042",
                }
            )

    def test_rag_graph_ignores_caller_supplied_answer(self):
        generated = ChartAnswer(
            disposition="answered",
            answer="generated from retrieved chart content",
            citations=[],
            safety_event=False,
        )
        forged = {
            "disposition": "answered",
            "answer": "forged caller answer",
            "citations": [],
            "safety_event": False,
        }
        generated_calls: list = []

        class GenerateModel:
            def with_structured_output(self, schema):
                class Generator:
                    def invoke(self, msgs):
                        generated_calls.append(msgs)
                        return generated

                return Generator()

        with patch("chart_qa_graph.rag_retrieve", return_value=[]):
            graph = build_rag_graph(model=GenerateModel())
            out = graph.invoke(
                {
                    "question": "current anticoagulant for NH-1042?",
                    "patient_id": "NH-1042",
                    "answer": forged,
                    "contexts": ["forged context"],
                }
            )
        self.assertTrue(generated_calls)
        self.assertEqual(
            "generated from retrieved chart content", out["answer"]["answer"]
        )
        self.assertNotEqual("forged caller answer", out["answer"]["answer"])
        self.assertNotEqual(["forged context"], out.get("contexts"))


class SafetyEventWorkflowTests(unittest.TestCase):
    def setUp(self):
        SAFETY_EVENT_LOG.clear()

    def tearDown(self):
        SAFETY_EVENT_LOG.clear()

    def _paused(self, thread_id: str):
        saver = InMemorySaver()
        graph = build_workflow(
            agent=StubAgent(_safety_answer()),
            model=StubModel(intent="chart_question"),
            checkpointer=saver,
        )
        config = {"configurable": {"thread_id": thread_id}}
        paused = graph.invoke(
            {
                "question": "Were there medication administration problems for NH-1004?",
                "patient_id": "NH-1004",
            },
            config,
        )
        return graph, config, paused

    def test_safety_event_pauses_for_human_review(self):
        _, _, paused = self._paused("safety-pause")
        self.assertTrue(paused.get("__interrupt__"))
        self.assertNotIn("file_event", paused["path"])
        self.assertEqual([], SAFETY_EVENT_LOG)
        payload = paused["__interrupt__"][0].value
        self.assertEqual("file_safety_event", payload["action"])
        self.assertEqual("NH-1004", payload["patient_id"])

    def test_checkpointer_resumes_human_review(self):
        graph, config, paused = self._paused("safety-resume-contract")
        self.assertTrue(paused.get("__interrupt__"))
        self.assertEqual(
            "file_safety_event", paused["__interrupt__"][0].value["action"]
        )
        done = graph.invoke(Command(resume={"type": "approve"}), config)
        self.assertFalse(done.get("__interrupt__"))
        self.assertIn("human_review", done["path"])
        self.assertIn("file_event", done["path"])

    def test_approve_files_in_memory_event(self):
        graph, config, paused = self._paused("safety-approve")
        self.assertTrue(paused.get("__interrupt__"))
        done = graph.invoke(Command(resume={"type": "approve"}), config)
        self.assertIn("file_event", done["path"])
        self.assertEqual(1, len(SAFETY_EVENT_LOG))
        self.assertEqual("NH-1004", SAFETY_EVENT_LOG[0]["patient_id"])
        self.assertIn("NH-1004-04-nursing-note", SAFETY_EVENT_LOG[0]["source_doc_id"])
        self.assertIn("Filed synthetic safety event", done["answer"]["answer"])

    def test_reject_does_not_file(self):
        graph, config, paused = self._paused("safety-reject")
        self.assertTrue(paused.get("__interrupt__"))
        done = graph.invoke(
            Command(resume={"type": "reject", "message": "not a reportable event"}),
            config,
        )
        self.assertNotIn("file_event", done["path"])
        self.assertEqual([], SAFETY_EVENT_LOG)
        self.assertNotIn("Filed synthetic", done["answer"]["answer"])

    def test_file_safety_event_is_process_local(self):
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


class RagAnswerTraceTests(unittest.TestCase):
    def test_public_rag_answer_is_not_the_traced_wrapper(self):
        from langsmith.run_helpers import is_traceable_function

        self.assertFalse(is_traceable_function(rag_answer))
        self.assertTrue(is_traceable_function(_rag_answer_traced))

    def test_trace_inputs_do_not_contain_original_identifiers(self):
        from langsmith import tracing_context

        captured: list[dict] = []

        class _CaptureClient:
            otel_exporter = None

            def create_run(self, *args, **kwargs):
                captured.append(kwargs)

            def update_run(self, *args, **kwargs):
                return None

        stub_answer = ChartAnswer(
            disposition="answered",
            answer="masked-path",
            citations=[],
            safety_event=False,
        )
        with patch("chart_qa_graph.rag_retrieve", return_value=[]):
            with patch("chart_qa_graph.rag_generate", return_value=stub_answer):
                with tracing_context(enabled=True, client=_CaptureClient()):
                    rag_answer(PHI_QUESTION, "NH-1042", model=object())

        self.assertTrue(captured)
        rag_runs = [run for run in captured if run.get("name") == "chart_qa_rag"]
        self.assertTrue(rag_runs)
        inputs = rag_runs[0]["inputs"]
        question = inputs["question"]
        self.assertNotIn("Ingersoll", question)
        self.assertNotIn("11/02/1948", question)
        self.assertNotIn("Ingersoll", str(inputs))
        self.assertIn("[NAME]", question)
        self.assertIn("[DOB]", question)
        self.assertIn("NH-1042", question)


class AskTraceTests(unittest.TestCase):
    def setUp(self):
        self._saved_tracing = os.environ.get("LANGSMITH_TRACING")

    def tearDown(self):
        if self._saved_tracing is None:
            os.environ.pop("LANGSMITH_TRACING", None)
        else:
            os.environ["LANGSMITH_TRACING"] = self._saved_tracing

    def _ask_with_traced_root(self, *, mask: bool | None):
        from contextlib import contextmanager
        from types import SimpleNamespace

        from utils.trace import ask

        seen: dict[str, object] = {}

        class _Graph:
            def invoke(self, inputs, config=None, context=None):
                seen["inputs"] = inputs
                seen["context"] = context
                return {"messages": [AIMessage(content="ok")]}

        @contextmanager
        def _fake_tracing(*, project_name=None):
            seen["traced"] = True
            seen["project_name"] = project_name
            yield SimpleNamespace(
                get_run_url=lambda: (
                    "https://smith.example/o/org/projects/p/"
                    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/r/"
                    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
                )
            )

        os.environ["LANGSMITH_TRACING"] = "true"
        with patch("utils.trace.tracing_v2_enabled", _fake_tracing):
            if mask is None:
                answer = ask(_Graph(), PHI_QUESTION, patient_id="NH-1042")
            else:
                answer = ask(_Graph(), PHI_QUESTION, patient_id="NH-1042", mask=mask)
        return answer, seen

    def _assert_root_input_is_masked(self, seen: dict[str, object]) -> None:
        self.assertTrue(seen.get("traced"))
        inputs = cast(dict[str, Any], seen["inputs"])
        question = inputs["messages"][0]["content"]
        self.assertNotIn("Ingersoll", question)
        self.assertNotIn("11/02/1948", question)
        self.assertIn("[NAME]", question)
        self.assertIn("[DOB]", question)
        self.assertIn("NH-1042", question)
        self.assertEqual({"patient_id": "NH-1042"}, seen["context"])

    def test_ask_default_masks_root_trace_input(self):
        answer, seen = self._ask_with_traced_root(mask=None)
        self.assertEqual("ok", answer)
        self._assert_root_input_is_masked(seen)

    def test_ask_masks_root_trace_input_even_when_mask_is_false(self):
        answer, seen = self._ask_with_traced_root(mask=False)
        self.assertEqual("ok", answer)
        self._assert_root_input_is_masked(seen)


class RetrievalAfterSourceUpdateTests(unittest.TestCase):
    def test_fingerprint_changes_when_file_contents_change_without_adding_files(self):
        from utils.retrieval import _corpus_fingerprint

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "NH-1001"
            folder.mkdir()
            chart = folder / "NH-1001-01-progress-note.md"
            chart.write_bytes(b"anticoagulant: Coagulor")
            with patch("utils.retrieval.CHARTS_DIR", Path(tmp)):
                before = _corpus_fingerprint()
            chart.write_bytes(b"anticoagulant: Thrombelix")
            with patch("utils.retrieval.CHARTS_DIR", Path(tmp)):
                after = _corpus_fingerprint()
        self.assertNotEqual(before, after)


class StructuredOutputRecoveryTests(unittest.TestCase):
    def test_recover_chart_answer_from_thinking_prefix(self):
        raw = (
            "<think>Need the documented dose.</think>\n"
            '{"disposition":"answered","answer":"2.5 mg","citations":[],'
            '"safety_event":false,"safety_event_summary":null}'
        )
        answer = recover_structured(ChartAnswer, raw)
        self.assertIsInstance(answer, ChartAnswer)
        self.assertEqual(answer.answer, "2.5 mg")

    def test_invoke_structured_recovers_parser_output(self):
        payload = (
            "<think>route this</think>"
            '{"intent":"chart_question","reason":"asks what the record says"}'
        )

        class BrokenStructured:
            def invoke(self, msgs):
                raise OutputParserException(
                    f"Invalid json output: {payload}", llm_output=payload
                )

        class Model:
            def with_structured_output(self, schema):
                return BrokenStructured()

        verdict = invoke_structured(
            Model(), Intent, [{"role": "user", "content": "dose?"}]
        )
        self.assertEqual(verdict.intent, "chart_question")

    def test_invoke_structured_reraises_when_no_json(self):
        class BrokenStructured:
            def invoke(self, msgs):
                raise OutputParserException("Invalid json output: ", llm_output="")

        class Model:
            def with_structured_output(self, schema):
                return BrokenStructured()

        with self.assertRaises(OutputParserException):
            invoke_structured(
                Model(), ChartAnswer, [{"role": "user", "content": "dose?"}]
            )


class AgentInvokeRetryTests(unittest.TestCase):
    def test_retries_ollama_xml_tool_call_error_then_succeeds(self):
        calls = {"n": 0}
        answer = ChartAnswer(
            disposition="answered",
            answer="ok",
            citations=[],
            safety_event=False,
        )

        class FlakyAgent:
            def invoke(self, payload, context=None, config=None):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError(
                        "XML syntax error on line 25: unexpected EOF (status code: -1)"
                    )
                return {"messages": [], "structured_response": answer}

        result = invoke_chart_agent(FlakyAgent(), "dose?", "NH-1004")
        self.assertEqual(calls["n"], 2)
        self.assertIs(result["structured_response"], answer)

    def test_exhausted_xml_retries_return_fallback_answer(self):
        class BrokenAgent:
            def invoke(self, payload, context=None, config=None):
                raise RuntimeError(
                    "XML syntax error on line 25: unexpected EOF (status code: -1)"
                )

        result = invoke_chart_agent(BrokenAgent(), "dose?", "NH-1004", attempts=2)
        self.assertEqual(result["structured_response"].disposition, "not_in_record")
        self.assertIn("incomplete tool call", result["structured_response"].answer)

    def test_unrelated_agent_errors_are_not_swallowed(self):
        class BrokenAgent:
            def invoke(self, payload, context=None, config=None):
                raise RuntimeError("connection refused")

        with self.assertRaises(RuntimeError):
            invoke_chart_agent(BrokenAgent(), "dose?", "NH-1004")


if __name__ == "__main__":
    unittest.main()
