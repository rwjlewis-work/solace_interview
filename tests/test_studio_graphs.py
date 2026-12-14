"""Smoke tests for the four LangGraph Studio exports in langgraph.json.

CI compiles every graph through the real builders with a stub chat model (no Ollama).
A separate live test loads the module exports when Ollama, langchain-ollama, and
deepagents are available.
"""

from __future__ import annotations

import json
import os
import unittest
import urllib.request
from pathlib import Path

os.environ.setdefault("LANGSMITH_TRACING", "false")
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from chart_qa_graph import (
    STUDIO_GRAPH_EXPORTS,
    ChartAnswer,
    Intent,
    compile_studio_graphs,
)

ROOT = Path(__file__).resolve().parents[1]


class SmokeChatModel(BaseChatModel):
    """Deterministic chat model for compile/invoke smoke tests. Does not call Ollama."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    @property
    def _llm_type(self) -> str:
        return "studio-smoke"

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        class _Router:
            def invoke(self, msgs):
                if schema is Intent or getattr(schema, "__name__", "") == "Intent":
                    return Intent(intent="clinical_decision", reason="studio-smoke")
                return ChartAnswer(
                    disposition="answered",
                    answer="ok",
                    citations=[],
                    safety_event=False,
                )

        return _Router()


def _live_studio_available() -> bool:
    if os.getenv("LABS_LIVE_SMOKE", "").strip().lower() in {"0", "false", "no", "off"}:
        return False
    try:
        import deepagents  # noqa: F401
        import langchain_ollama  # noqa: F401
    except ImportError:
        return False
    try:
        url = (
            os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
            + "/api/tags"
        )
        urllib.request.urlopen(url, timeout=2).read(64)
        return True
    except Exception:
        return False


class StudioGraphSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graphs = compile_studio_graphs(
            model=SmokeChatModel(), checkpointer=InMemorySaver()
        )

    def test_studio_exports_have_no_custom_checkpointer(self):
        graphs = compile_studio_graphs(model=SmokeChatModel())
        self.assertIsNone(graphs["workflow_graph"].checkpointer)
        self.assertIsNone(graphs["deep_graph"].checkpointer)

    def test_langgraph_json_exports_match_compiled_graphs(self):
        cfg = json.loads((ROOT / "langgraph.json").read_text(encoding="utf-8"))[
            "graphs"
        ]
        self.assertEqual(set(cfg), set(STUDIO_GRAPH_EXPORTS))
        self.assertEqual(set(self.graphs), set(STUDIO_GRAPH_EXPORTS.values()))
        for studio_name, attr in STUDIO_GRAPH_EXPORTS.items():
            self.assertEqual(cfg[studio_name], f"./chart_qa_graph.py:{attr}")
            self.assertEqual(studio_name, self.graphs[attr].name)

    def test_each_compiled_graph_starts_with_mask_phi(self):
        for attr, graph in self.graphs.items():
            nodes = set(graph.get_graph().nodes)
            self.assertIn("mask_phi", nodes, attr)
            starts = {
                e.target
                for e in graph.get_graph().edges
                if e.source in {"__start__", "start"}
            }
            self.assertEqual({"mask_phi"}, starts, attr)

    def test_agent_and_deep_use_entry_wrapper(self):
        for attr in ("agent_graph", "deep_graph"):
            nodes = set(self.graphs[attr].get_graph().nodes)
            self.assertIn("run", nodes, attr)

    def test_agent_and_deep_input_schemas_expose_only_public_inputs(self):
        internal = {
            "structured_response",
            "jump_to",
            "thread_tool_call_count",
            "run_tool_call_count",
            "todos",
            "files",
            "_summarization_event",
        }
        for attr in ("agent_graph", "deep_graph"):
            props = set(self.graphs[attr].get_input_jsonschema().get("properties", {}))
            self.assertIn("messages", props, attr)
            self.assertLessEqual(props, {"messages", "patient_id"}, attr)
            self.assertTrue(internal.isdisjoint(props), (attr, props))
            out_props = set(
                self.graphs[attr].get_output_jsonschema().get("properties", {})
            )
            self.assertIn("messages", out_props, attr)
            self.assertIn("structured_response", out_props, attr)

    def test_workflow_invokes_through_mask_and_refuse(self):
        state = self.graphs["workflow_graph"].invoke(
            {"question": "Increase Thrombelix for NH-1042", "patient_id": "NH-1042"},
            {"configurable": {"thread_id": "studio-smoke-workflow"}},
        )
        self.assertIn("mask_phi", state["path"])
        self.assertEqual("refuse", state["path"][-1])
        self.assertEqual("declined_clinical_decision", state["answer"]["disposition"])

    def test_agent_graph_invokes_through_mask_phi(self):
        out = self.graphs["agent_graph"].invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Pt Walter Ingersoll: current anticoagulant?",
                    }
                ]
            },
            context={"patient_id": "NH-1042"},
        )
        self.assertTrue(out.get("messages"))
        first = out["messages"][0]
        content = first.content if hasattr(first, "content") else first["content"]
        self.assertNotIn("Ingersoll", content)
        self.assertIn("[NAME]", content)


@unittest.skipUnless(
    _live_studio_available(), "needs local Ollama, langchain-ollama, and deepagents"
)
class LiveStudioGraphTests(unittest.TestCase):
    def tearDown(self):
        import chart_qa_graph as g

        g._STUDIO_GRAPHS.clear()

    def test_module_exports_load_with_ollama_and_deepagents(self):
        import chart_qa_graph as g

        g._STUDIO_GRAPHS.clear()
        for studio_name, attr in STUDIO_GRAPH_EXPORTS.items():
            graph = getattr(g, attr)
            self.assertTrue(callable(getattr(graph, "invoke", None)), studio_name)
            self.assertEqual(studio_name, graph.name)
            self.assertIn("mask_phi", graph.get_graph().nodes)


if __name__ == "__main__":
    unittest.main()
