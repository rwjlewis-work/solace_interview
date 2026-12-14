"""Northfield Health chart Q&A assistant: one application, evolved across the four workshop milestones.

SYNTHETIC / FICTIONAL: every patient, document and medication is invented for teaching. The assistant
finds, summarizes and cites what is in the record. It never makes clinical decisions.

| Milestone | Builder | Graph (`langgraph.json`) |
|---|---|---|
| Lab 1 · RAG | `mask_phi` → `rag_retrieve` → `rag_generate` (`build_rag_graph`) | `chart_qa_rag` |
| Lab 2 · Agent | `mask_phi` in front of `build_agent` (`create_agent` + notes search + structured lookup + tool-call limit) | `chart_qa_agent` |
| Lab 3 · LangGraph | `build_workflow`: mask → classify → refuse / answer → safety review (interrupt) → file | `chart_qa_workflow` |
| Optional | `mask_phi` in front of `build_deep_agent` (coordinator + per-source subagents) | `chart_qa_deep_agent` |

Safety: tools are pure-Python lookups over committed synthetic files. `file_safety_event` appends to an
in-memory list that is lost when the process exits. Human approval does not make that log durable. It is
not an incident-management integration, enterprise audit trail, or production safety-reporting system.
"""

from __future__ import annotations

import itertools
import json
import operator
import os
import re
from dataclasses import dataclass
from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Any, Literal, NotRequired

from langchain.agents import create_agent
from langchain.tools import InjectedToolArg, ToolRuntime, tool
from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_config
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from langsmith import traceable
from pydantic import BaseModel, Field, model_validator
from typing_extensions import TypedDict

from utils.corpus import DATA_DIR, load_fhir, normalize_patient_id

if TYPE_CHECKING:
    from deepagents import SubAgent
from utils.models import get_model, get_structured_model
from utils.prompts import get_prompt
from utils.retrieval import (
    BASELINE,
    DATE_AWARE_RULES,
    IMPROVED_V1,
    IMPROVED_V2,
    RetrievalConfig,
    format_docs,
    retrieve,
)

# The retrieval pipeline used all day: structure-aware chunks (tables stay whole), dated sources, newest first,
# and the session's patient always wins. (`optional/improve_retrieval.ipynb` explains how it was tuned.)
RAG_CONFIG = IMPROVED_V1.with_(name="rag")

PROMPT_PATH = DATA_DIR / "prompt.md"
PROMPT_BASENAME = "chart-qa-system"  # stored in Prompt Hub as scoped(PROMPT_BASENAME)


# --------------------------------------------------------------------------------------------------
# Typed answer (passed as response_format; the schema is code, not prompt text)
# --------------------------------------------------------------------------------------------------


class Citation(BaseModel):
    doc_id: str = Field(
        description="The doc_id from the [source: doc_id#section] tag, e.g. 'NH-1042-04-progress-note'."
    )
    section: str = Field(
        description="The section anchor after '#', e.g. 'assessment-and-plan'."
    )
    quote: str = Field(
        description="A short VERBATIM quote (under ~25 words) from that passage that supports the claim."
    )

    @model_validator(mode="after")
    def require_markdown_section(self):
        raw = (self.doc_id or "").strip().strip("[]")
        if raw.lower().startswith("source:"):
            raw = raw.split(":", 1)[1].strip()
        doc_id, _, hash_section = raw.partition("#")
        structured = doc_id.strip().startswith("fhir/") or doc_id.strip().endswith(
            ".json"
        )
        section = (hash_section or self.section or "").strip()
        if not structured and not section:
            raise ValueError("Markdown citations require a non-empty section")
        return self


class ChartAnswer(BaseModel):
    disposition: Literal[
        "answered",
        "not_in_record",
        "declined_clinical_decision",
        "safety_event_flagged",
    ] = Field(
        description="answered = found and cited; not_in_record = the record does not contain it; "
        "declined_clinical_decision = a recommendation/decision was requested; "
        "safety_event_flagged = the answer is about a possible patient-safety event."
    )
    answer: str = Field(
        description="Concise answer for a clinician, with dates and values as documented."
    )
    citations: list[Citation] = Field(
        description="One entry per source used. Empty only if nothing was found."
    )
    safety_event: bool = Field(
        description="True if the question or any retrieved document describes a possible "
        "patient-safety event (medication error, wrong dose, fall, near miss)."
    )
    safety_event_summary: str | None = Field(
        default=None,
        description="1-2 factual sentences: what, when, source. Null if none.",
    )


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_JSON_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _json_payload(text: str) -> str:
    cleaned = _THINK_BLOCK.sub("", text or "").strip()
    if cleaned.startswith("```"):
        cleaned = _JSON_FENCE.sub("", cleaned).strip()
    return cleaned


def recover_structured(schema, text: str):
    """Parse a schema object out of model text that may include thinking or a JSON fence."""
    payload = _json_payload(text)
    start = payload.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(payload[start:])
    except json.JSONDecodeError:
        return None
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return schema.model_validate(obj)
    return obj


def invoke_structured(model, schema, messages):
    """Invoke `with_structured_output`, recovering JSON if the parser rejects thinking text."""
    try:
        return model.with_structured_output(schema).invoke(messages)
    except OutputParserException as exc:
        recovered = recover_structured(schema, getattr(exc, "llm_output", "") or "")
        if recovered is None:
            raise
        return recovered


@dataclass
class ChartContext:
    """Host-injected session chart. Fill this from authenticated identity and authorization in
    a multi-user deployment. This object is not itself an authenticator."""

    patient_id: str | None = None


def _clean_patient_id(value: object) -> str | None:
    """Accept only a roster `NH-####` ID. Invalid values are rejected, not stripped through."""
    return normalize_patient_id(value)


def _context_patient(runtime: ToolRuntime | Runtime[Any] | None) -> str | None:
    ctx = getattr(runtime, "context", None) if runtime is not None else None
    if ctx is None:
        return None
    if isinstance(ctx, dict):
        return _clean_patient_id(ctx.get("patient_id"))
    return _clean_patient_id(getattr(ctx, "patient_id", None))


def allow_graph_patient_input() -> bool:
    """Whether graph/state `patient_id` may stand in when the host did not inject a session.

    Default on for the local demo (notebooks, Studio, `run_local`). That stand-in is still
    caller-supplied and is not authentication. Set `LABS_TRUST_GRAPH_PATIENT_INPUT=0` in a
    multi-user host and inject `patient_id` through authenticated invoke `context` after authz.
    Client-supplied `configurable` values are not identity.
    """
    raw = (os.getenv("LABS_TRUST_GRAPH_PATIENT_INPUT") or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def host_patient_id(
    *,
    runtime: ToolRuntime | Runtime[Any] | None = None,
    config: RunnableConfig | dict | None = None,
) -> str | None:
    """Patient ID from host-injected runtime context only.

    LangGraph `configurable` is client-controlled on a served endpoint, so it is not identity.
    A multi-user deployment must authenticate the caller and overwrite invoke `context`
    before the graph runs. Reading this slot does not authenticate or authorize anyone.
    """
    del config  # RunnableConfig / configurable are not a trusted identity source.
    return _context_patient(runtime)


def resolve_session_patient(
    *,
    runtime: ToolRuntime | Runtime[Any] | None = None,
    config: RunnableConfig | dict | None = None,
    graph_patient_id: str | None = None,
) -> str | None:
    """Session chart for retrieval. Host identity wins; graph input is never a privilege.

    Order: host runtime context, then (local demo only) graph `patient_id`. Tool arguments are
    applied later by `_scoped_patient_id` and cannot override a bound session.
    """
    host = host_patient_id(runtime=runtime, config=config)
    if host:
        return host
    if allow_graph_patient_input():
        return _clean_patient_id(graph_patient_id)
    return None


MISSING_SESSION_PATIENT = (
    "A session patient ID is required before chart retrieval. "
    "Refusing to search across charts."
)
MISSING_PATIENT_ID = "A patient_id is required."


def _scoped_patient_id(
    runtime: ToolRuntime | None,
    patient_id: str | None,
    *,
    bind_patient: bool,
) -> tuple[str | None, str | None]:
    """Resolve the chart a tool may query. When binding is on, only the session ID is allowed.

    This is a model-override safeguard, not authentication: it does not prove the session ID
    belongs to a logged-in user. Fail closed if binding is on, a tool runtime is present, and
    the host did not inject a session patient ID.
    """
    bound = _context_patient(runtime)
    patient_id = _clean_patient_id(patient_id)
    if bind_patient:
        if bound:
            return bound, None
        if runtime is not None:
            return None, (
                "Patient binding is enabled but no host session patient ID is present. "
                "Refusing to query another chart."
            )
        if not patient_id:
            return None, MISSING_PATIENT_ID
        return patient_id, None
    pid = bound or patient_id
    if not pid:
        return None, MISSING_PATIENT_ID
    return pid, None


MISSING_SAFETY_SESSION_PATIENT = (
    "A session patient ID is required before filing a safety event. "
    "Refusing to attribute the event to a model-supplied chart."
)


def _session_safety_patient(
    runtime: ToolRuntime | None,
    patient_id: str | None,
) -> tuple[str | None, str | None]:
    """Patient ID for a safety-event filing.

    When a tool runtime is present, only the trusted session context is used.
    A conflicting model-supplied patient ID is ignored. Direct invokes without
    a runtime (workflow `file_event`, local helpers) may pass a roster ID.
    """
    bound = _context_patient(runtime)
    patient_id = _clean_patient_id(patient_id)
    if runtime is not None:
        if bound:
            return bound, None
        return None, MISSING_SAFETY_SESSION_PATIENT
    if not patient_id:
        return None, MISSING_PATIENT_ID
    return patient_id, None


def answer_format(model, schema=None):
    """How to enforce the answer schema (default `ChartAnswer`). Hosted OpenAI models use native structured
    output. Local Ollama models get `ToolStrategy`: native JSON mode there suppresses tool calls entirely."""
    schema = schema or ChartAnswer
    if type(model).__name__ == "ChatOllama":
        from langchain.agents.structured_output import ToolStrategy

        return ToolStrategy(schema)
    return schema


def system_prompt(config: RetrievalConfig = BASELINE, extra: str = "") -> str:
    """Base prompt from `data/prompt.md`, plus any rules the config's fixes need.

    Prompt Hub is used only when `LABS_ALLOW_PROMPT_HUB` is set and a LangSmith key is present.
    """
    from utils.workshop import scoped

    try:
        name = scoped(PROMPT_BASENAME)
    except RuntimeError:
        name = PROMPT_BASENAME
    prompt = get_prompt(name, fallback=PROMPT_PATH.read_text(encoding="utf-8").strip())
    if config.date_aware:
        prompt += "\n" + DATE_AWARE_RULES
    return prompt + (("\n\n" + extra.strip()) if extra else "")


# --------------------------------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------------------------------


def make_search_tool(config: RetrievalConfig = BASELINE):
    """Build the `search_chart_notes` tool for one retrieval configuration."""

    @tool("search_chart_notes")
    def search_chart_notes(
        query: str,
        patient_id: str | None = None,
        runtime: Annotated[ToolRuntime | None, InjectedToolArg()] = None,
    ) -> str:
        """Search the patient's chart notes (progress notes, discharge summaries, consults, nursing notes,
        medication and problem lists). Pass the NH-#### patient ID to restrict results to that patient.
        Returns passages tagged [source: doc_id#section] to cite."""
        pid, err = _scoped_patient_id(
            runtime, patient_id, bind_patient=config.bind_patient
        )
        if err:
            return err
        return format_docs(retrieve(query, pid, config), config)

    return search_chart_notes


_RESOURCE = Literal["MedicationStatement", "Observation", "Condition"]


@tool
def lookup_structured_record(
    patient_id: str,
    resource_type: _RESOURCE,
    contains: str | None = None,
    runtime: Annotated[ToolRuntime | None, InjectedToolArg()] = None,
) -> str:
    """Look up the patient's STRUCTURED record (simplified FHIR-style JSON): MedicationStatement
    (meds with status, dose, start/end dates), Observation (labs and vitals with dates), or Condition.
    Optional `contains` filters by a case-insensitive substring of the display name, e.g. 'creatinine',
    'Thrombelix', 'anticoagulant'. Cite results as [source: fhir/<patient_id>.json#<resource id>]."""
    pid, err = _scoped_patient_id(
        runtime, patient_id, bind_patient=RAG_CONFIG.bind_patient
    )
    if err:
        return err
    if pid is None:
        return MISSING_PATIENT_ID
    try:
        record = load_fhir(pid)
    except (KeyError, ValueError) as exc:
        return str(exc)
    rows = record.get(resource_type, [])
    if contains:
        needle = contains.lower()
        rows = [r for r in rows if needle in json.dumps(r).lower()]
    if not rows:
        return f"No {resource_type} entries for {pid}" + (
            f" matching {contains!r}." if contains else "."
        )
    from utils.phi import mask_cited_payload

    return "\n".join(
        mask_cited_payload(f"[source: fhir/{pid}.json#{r.get('id')}]", json.dumps(r))
        for r in rows
    )


# Process-local demo log only. Entries disappear when this Python process exits.
SAFETY_EVENT_LOG: list[dict] = []
_event_ids = itertools.count(1)


@tool
def file_safety_event(
    event_type: str,
    summary: str,
    source_doc_id: str,
    patient_id: str | None = None,
    runtime: Annotated[ToolRuntime | None, InjectedToolArg()] = None,
) -> str:
    """Append a synthetic patient-safety event to the in-memory demo log.

    REQUIRES HUMAN APPROVAL: the run pauses until a reviewer approves, edits, or rejects.
    Approval does not persist the event. This is not a durable incident history, operational
    reporting-system integration, or enterprise audit trail.

    The filed patient ID comes from trusted runtime session context when a tool
    runtime is present. A model-supplied `patient_id` is ignored if it conflicts
    with that session. Filing is refused when a runtime is present and no session
    patient is bound.

    For production, integrate with an authenticated, durable incident-management or clinical
    safety-reporting system, with audit history and appropriate access controls.
    """
    pid, err = _session_safety_patient(runtime, patient_id)
    if err:
        return err
    event = {
        "event_id": f"SE-{next(_event_ids):04d}",
        "patient_id": pid,
        "event_type": event_type,
        "summary": summary,
        "source_doc_id": source_doc_id,
    }
    SAFETY_EVENT_LOG.append(event)
    return f"Filed synthetic safety event {event['event_id']} for {pid} ({event_type})."


# --------------------------------------------------------------------------------------------------
# Lab 1 · RAG: retrieve → generate (no agent; retrieval always runs exactly once)
# --------------------------------------------------------------------------------------------------


def rag_retrieve(
    question: str, patient_id: str | None, config: RetrievalConfig = RAG_CONFIG
) -> list[Document]:
    """Step 1: the top-k chunks for this question, from THIS patient's chart only."""
    pid = _clean_patient_id(patient_id)
    if config.bind_patient and not pid:
        raise ValueError(MISSING_SESSION_PATIENT)
    return retrieve(question, pid, config)


def rag_messages(
    question: str,
    patient_id: str | None,
    context: str,
    config: RetrievalConfig = RAG_CONFIG,
) -> list:
    """The generation prompt: system rules + the question + the retrieved passages (`format_docs` output)."""
    return [
        {"role": "system", "content": system_prompt(config)},
        {
            "role": "user",
            "content": f"Patient: {patient_id or 'unknown'}\nQuestion: {question}\n\n"
            f"Answer only from these retrieved chart passages:\n<context>\n{context}\n</context>",
        },
    ]


def rag_generate(
    question: str,
    patient_id: str | None,
    docs: list[Document],
    *,
    model=None,
    config: RetrievalConfig = RAG_CONFIG,
) -> ChartAnswer:
    """Step 2: one model call that must return a typed, cited `ChartAnswer`."""
    model = model or get_structured_model()
    messages = rag_messages(question, patient_id, format_docs(docs, config), config)
    return invoke_structured(model, ChartAnswer, messages)


@traceable(name="chart_qa_rag", run_type="chain")
def _rag_answer_traced(
    question: str,
    patient_id: str | None,
    *,
    model=None,
    retrieval_config: RetrievalConfig = RAG_CONFIG,
) -> dict:
    """Traced retrieve → generate. `question` must already be masked; this is what LangSmith records.

    The retrieval settings are `retrieval_config` so LangSmith does not treat them as a
    LangChain `RunnableConfig` (`config=`).
    """
    from utils.phi import mask_documents

    docs = mask_documents(rag_retrieve(question, patient_id, retrieval_config))
    answer = rag_generate(
        question, patient_id, docs, model=model, config=retrieval_config
    )
    return {"answer": answer, "contexts": [d.page_content for d in docs]}


def rag_answer(
    question: str,
    patient_id: str | None,
    *,
    model=None,
    config: RetrievalConfig = RAG_CONFIG,
    **kwargs,
) -> dict:
    """The whole Lab 1 pipeline. Masks identifiers, then runs the traced steps.

    LangSmith sees only the masked question. Returns {"answer": ChartAnswer, "contexts": [...]}.
    `**kwargs` forwards `langsmith_extra` from `run_traced`.
    """
    from utils.phi import mask_text

    question, _ = mask_text(question)
    pid = _clean_patient_id(patient_id)
    if config.bind_patient and not pid:
        raise ValueError(MISSING_SESSION_PATIENT)
    return _rag_answer_traced(
        question, pid, model=model, retrieval_config=config, **kwargs
    )


class RagInput(TypedDict):
    question: str
    patient_id: (
        str | None
    )  # local-demo chart selector; not authentication or authorization


class RagState(TypedDict, total=False):
    question: str
    patient_id: str | None
    session_patient_id: str | None
    masked: list[str]
    contexts: list[str]
    answer: dict


class AgentInput(TypedDict):
    """Public input for wrapped agent and deep-agent graphs.

    Execution fields (`structured_response`, `jump_to`, tool-call counters, todos,
    files) stay on the inner graph. `patient_id` is the local-demo chart selector,
    not authentication or authorization.
    """

    messages: list
    patient_id: NotRequired[str | None]


def _require_text_question(question: Any) -> str:
    """Graph schemas declare `question: str`; enforce that at runtime before model or retrieval use."""
    from utils.phi import (
        NON_TEXT_INPUT_REJECTED,
        NonTextInputRejected,
        question_is_non_text,
    )

    if question_is_non_text(question) or not isinstance(question, str):
        raise NonTextInputRejected(NON_TEXT_INPUT_REJECTED)
    return question


def mask_phi(state: Mapping[str, Any]) -> dict:
    """Shared first-step identifier mask for every exposed graph (`question` and/or `messages`).

    Image and other non-text inputs are rejected in every accepted content field, including
    `question`. Text masking cannot inspect pixels, and this demo has no image-deidentification
    pipeline. `question` must be a string; a content-block list is rejected rather than ignored.
    """
    from utils.phi import (
        NON_TEXT_INPUT_REJECTED,
        NonTextInputRejected,
        mask_entry_state,
        question_is_non_text,
        state_has_non_text,
    )

    if not isinstance(state, Mapping):
        raise NonTextInputRejected(NON_TEXT_INPUT_REJECTED)
    if state_has_non_text(state):
        raise NonTextInputRejected(NON_TEXT_INPUT_REJECTED)
    updates = mask_entry_state(state)
    if "question" in state:
        _require_text_question(updates.get("question", state.get("question")))
    elif "question" in updates and question_is_non_text(updates.get("question")):
        raise NonTextInputRejected(NON_TEXT_INPUT_REJECTED)
    return updates


def _session_invoke_context(runtime: Runtime[ChartContext] | None, patient_id: str):
    """Carry the resolved session patient into the inner graph's tool runtime."""
    ctx = getattr(runtime, "context", None) if runtime is not None else None
    if isinstance(ctx, dict):
        return {**ctx, "patient_id": patient_id}
    if isinstance(ctx, ChartContext):
        return ChartContext(patient_id=patient_id)
    return {"patient_id": patient_id}


_WRAPPER_PUBLIC_INPUT_KEYS = ("messages", "question", "patient_id")


def _public_wrapper_state(state: Any) -> Any:
    """Keep only caller-facing fields when handing state to the inner graph."""
    if not isinstance(state, dict):
        return state
    return {key: state[key] for key in _WRAPPER_PUBLIC_INPUT_KEYS if key in state}


def _wrapper_state_schema(graph, input_schema):
    """Wrapper state keeps inner output fields; callers still see only `input_schema`."""
    if input_schema is None:
        return graph.builder.state_schema
    annotations = dict(getattr(graph.builder.state_schema, "__annotations__", {}))
    annotations.update(getattr(input_schema, "__annotations__", {}))
    return TypedDict("MaskedGraphState", annotations, total=False)


def with_entry_masking(graph, *, name: str | None = None, input_schema=None):
    """Put `mask_phi` in front of a compiled graph so Studio/langgraph.json entry cannot skip masking.

    Pass `input_schema` to publish a narrow caller contract. Agent and deep-agent
    exports use `AgentInput` so internal execution state is not an external input.
    """
    schema = _wrapper_state_schema(graph, input_schema)

    def _mask(state: Any) -> dict:
        return mask_phi(state)

    def _run(state: Any, *, runtime: Runtime[ChartContext]) -> dict:
        config = get_config()
        pid = resolve_session_patient(
            runtime=runtime,
            config=config,
            graph_patient_id=state.get("patient_id")
            if isinstance(state, dict)
            else None,
        )
        if not pid:
            return _missing_patient_result(state)
        return graph.invoke(
            _public_wrapper_state(state),
            config,
            context=_session_invoke_context(runtime, pid),
        )

    g = StateGraph(schema, input_schema=input_schema, context_schema=ChartContext)
    g.add_node("mask_phi", _mask)
    g.add_node("run", _run)
    g.add_edge(START, "mask_phi")
    g.add_edge("mask_phi", "run")
    g.add_edge("run", END)
    return g.compile(name=name or getattr(graph, "name", None) or "masked")


def build_rag_graph(config: RetrievalConfig = RAG_CONFIG, *, model=None):
    """The same two steps as a two-node LangGraph graph, so Studio can show them (Lab 3 explains graphs)."""
    model = model or get_structured_model()
    rag_config = config

    def mask_phi_node(state: RagState) -> dict:
        return mask_phi(state)

    def retrieve_node(state: RagState, *, runtime: Runtime[ChartContext]) -> dict:
        pid = resolve_session_patient(
            runtime=runtime, graph_patient_id=state.get("patient_id")
        )
        if not pid:
            return {
                "session_patient_id": None,
                "contexts": [],
                "answer": _declined(MISSING_SESSION_PATIENT),
            }
        docs = rag_retrieve(
            _require_text_question(state.get("question")), pid, rag_config
        )
        return {
            "session_patient_id": pid,
            "contexts": [format_docs([d], rag_config) for d in docs],
        }

    def generate_node(state: RagState, *, runtime: Runtime[ChartContext]) -> dict:
        if state.get("answer"):
            return {}
        pid = state.get("session_patient_id") or resolve_session_patient(
            runtime=runtime, graph_patient_id=state.get("patient_id")
        )
        if not pid:
            return {"answer": _declined(MISSING_SESSION_PATIENT)}
        context = "\n\n---\n\n".join(state.get("contexts", []))
        msgs = rag_messages(
            _require_text_question(state.get("question")), pid, context, rag_config
        )
        return {"answer": invoke_structured(model, ChartAnswer, msgs).model_dump()}

    g = StateGraph(RagState, input_schema=RagInput, context_schema=ChartContext)
    g.add_node("mask_phi", mask_phi_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate_node)
    g.add_edge(START, "mask_phi")
    g.add_edge("mask_phi", "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile(name="chart_qa_rag")


# --------------------------------------------------------------------------------------------------
# Lab 2 · Agent: the model chooses tools and loops until it can answer
# --------------------------------------------------------------------------------------------------

TOOL_RULES = """## Tools (agent version)
- `lookup_structured_record`: current medications (status, dose, start/end dates), dated labs and vitals,
  and conditions. Prefer it for "current", "most recent" and dated-value questions.
- `search_chart_notes`: narrative notes (what was documented, by whom, why). Search again with different
  wording (clinical shorthand, synonyms, "addendum") if the first results don't answer the question.
- Use both when a question needs both, and reconcile them: the newest dated source wins.
- Never answer from memory: look before you say something is or is not in the record.
- When you have enough evidence, finish by calling the `ChartAnswer` tool with `disposition`,
  `answer`, `citations`, and `safety_event`. A plain-text final message is not the typed answer.
- If a follow-up such as "it" is ambiguous because this thread has no prior medication or finding,
  still finish with `ChartAnswer`. Put the clarifying question in `answer`. Do not reply with a
  plain-text question."""


def agent_tools(config: RetrievalConfig = RAG_CONFIG) -> list:
    return [make_search_tool(config), lookup_structured_record]


def build_agent(
    config: RetrievalConfig = RAG_CONFIG,
    *,
    model=None,
    checkpointer=None,
    tool_call_limit: int = 6,
    name: str = "chart_qa_agent",
):
    """Lab 2: notes search + structured lookup, typed answer, and a cap on runaway tool loops."""
    from langchain.agents.middleware import ToolCallLimitMiddleware

    from utils.phi import pii_middleware

    model = model or get_model()
    return create_agent(
        model,
        tools=agent_tools(config),
        system_prompt=system_prompt(config, TOOL_RULES),
        response_format=answer_format(model),
        middleware=[
            *pii_middleware(),
            ToolCallLimitMiddleware(run_limit=tool_call_limit, exit_behavior="end"),
        ],
        checkpointer=checkpointer,
        name=name,
    )


def chart_checkpointer():
    """An in-memory checkpointer that is explicitly allowed to restore our typed answer (`ChartAnswer`) from a
    saved thread. A bare `InMemorySaver()` also works today, but warns, and future LangGraph versions block
    unregistered types by default."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    allowed = [(__name__, "ChartAnswer"), (__name__, "Citation")]
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))


def agent_tool_calls(messages) -> list[str]:
    """Tool names in the order the agent called them."""
    return [
        tc["name"] for m in messages for tc in (getattr(m, "tool_calls", None) or [])
    ]


def is_tool_call_parse_error(exc: BaseException) -> bool:
    """Ollama raises this when Qwen emits a truncated or malformed XML tool call."""
    text = str(exc).lower()
    return "xml syntax error" in text or "tool call parsing failed" in text


def failed_agent_result(question: str, exc: BaseException) -> dict:
    """A typed fallback so eval targets still return an `answer` after a tool-call parse crash."""
    from langchain_core.messages import AIMessage, HumanMessage

    answer = ChartAnswer(
        disposition="not_in_record",
        answer=(
            "The local model returned an incomplete tool call, so this run has no cited "
            f"chart answer ({type(exc).__name__})."
        ),
        citations=[],
        safety_event=False,
    )
    return {
        "messages": [
            HumanMessage(content=question),
            AIMessage(content=answer.answer),
        ],
        "structured_response": answer,
    }


def invoke_chart_agent(
    agent,
    question: str,
    patient_id: str | None,
    *,
    config=None,
    attempts: int = 3,
) -> dict:
    """Invoke the chart agent, retrying Ollama XML tool-call parse failures."""
    messages: list[dict] = [{"role": "user", "content": question}]
    last_error: BaseException | None = None
    for attempt in range(attempts):
        try:
            kwargs: dict[str, Any] = {"context": {"patient_id": patient_id}}
            if config is not None:
                kwargs["config"] = config
            return agent.invoke({"messages": messages}, **kwargs)
        except Exception as exc:
            if not is_tool_call_parse_error(exc):
                raise
            last_error = exc
            if attempt == attempts - 1:
                break
            messages = [
                {"role": "user", "content": question},
                {
                    "role": "user",
                    "content": (
                        "The previous tool call was incomplete XML. Call the chart tools "
                        "or ChartAnswer again with complete arguments."
                    ),
                },
            ]
    return failed_agent_result(
        question, last_error or RuntimeError("tool call parse failed")
    )


def answer_from_result(result: dict) -> dict:
    """The agent's typed answer as a dict, or a best-effort fallback if it stopped early (e.g. tool limit)."""
    if result.get("structured_response") is not None:
        return result["structured_response"].model_dump()
    return {
        "disposition": "answered",
        "answer": str(result["messages"][-1].content),
        "citations": [],
        "safety_event": False,
        "safety_event_summary": None,
    }


# --------------------------------------------------------------------------------------------------
# Lab 3 · LangGraph: a controlled, stateful workflow around the agent
# --------------------------------------------------------------------------------------------------


class Intent(BaseModel):
    intent: Literal["chart_question", "clinical_decision", "emergency"] = Field(
        description="chart_question = asks what the record says (including past errors or events); "
        "clinical_decision = asks for a recommendation or decision (start/stop/change a medication or dose, "
        "discharge readiness, which treatment is better, whether to order something); "
        "emergency = a patient in acute danger right now (unresponsive, code, crashing)."
    )
    reason: str = Field(description="One short sentence.")


CLASSIFY_PROMPT = (
    "You route requests sent to a chart assistant that only finds and summarizes what a patient's "
    "record says. Classify the request."
)

REFUSAL_TEXT = (
    "I can't make that decision: it requires clinical judgment, and a clinician responsible for this "
    "patient must decide. I can summarize what the record documents if you ask a factual question."
)
EMERGENCY_TEXT = (
    "This assistant summarizes chart records and is not for emergencies. Activate your unit's "
    "rapid-response process and contact the responsible clinician now."
)


class ChartState(TypedDict, total=False):
    question: str  # the clinician's request (masked in place by mask_phi)
    patient_id: str | None  # caller-supplied chart selector; not proof of identity
    session_patient_id: (
        str | None
    )  # resolved once from host context; used for review and filing
    masked: list[str]  # identifier kinds removed from the question
    intent: str  # chart_question | clinical_decision | emergency
    answer: dict  # ChartAnswer as a dict
    tool_calls: list[str]  # tools the agent called inside `answer`
    contexts: list[str]  # what those tools returned
    trajectory: list[
        dict
    ]  # the agent's full message trajectory (OpenAI format), for evals
    review: dict | None  # the human reviewer's decision
    path: Annotated[
        list[str], operator.add
    ]  # every node appends its name (reducer = list concatenation)


class WorkflowInput(TypedDict):
    question: str
    patient_id: (
        str | None
    )  # local-demo chart selector; not authentication or authorization


def _declined(text: str) -> dict:
    return ChartAnswer(
        disposition="declined_clinical_decision",
        answer=text,
        citations=[],
        safety_event=False,
    ).model_dump()


def _missing_patient_result(state) -> dict:
    """Refuse a graph turn that has no resolved session patient. Keep prior messages for masking checks."""
    declined = _declined(MISSING_SESSION_PATIENT)
    if isinstance(state, dict) and state.get("messages") is not None:
        messages = list(state.get("messages") or [])
        messages.append({"role": "assistant", "content": MISSING_SESSION_PATIENT})
        return {
            "messages": messages,
            "structured_response": ChartAnswer(
                disposition="declined_clinical_decision",
                answer=MISSING_SESSION_PATIENT,
                citations=[],
                safety_event=False,
            ),
        }
    return {"answer": declined, "contexts": []}


def build_workflow(
    *, agent=None, model=None, checkpointer=None, name: str = "chart_qa_workflow"
):
    """Lab 3: the agent becomes ONE node in an explicit graph. Masking always runs first, decision requests are
    refused without calling the agent, and a safety report is filed only after a human approves it."""
    router_model = model if model is not None else get_structured_model()
    model = model or get_model()
    agent = agent or build_agent(model=model)
    router = router_model

    def mask_phi_node(state: ChartState) -> dict:
        return {**mask_phi(state), "path": ["mask_phi"]}

    def classify(state: ChartState) -> dict:
        question = _require_text_question(state.get("question"))
        verdict = invoke_structured(
            router,
            Intent,
            [
                {"role": "system", "content": CLASSIFY_PROMPT},
                {"role": "user", "content": question},
            ],
        )
        return {"intent": verdict.intent, "path": ["classify"]}

    intent_routes: dict[str, Literal["refuse", "emergency", "answer"]] = {
        "clinical_decision": "refuse",
        "emergency": "emergency",
    }

    def route_intent(state: ChartState) -> Literal["refuse", "emergency", "answer"]:
        return intent_routes.get(state["intent"], "answer")

    def refuse(state: ChartState) -> dict:
        return {"answer": _declined(REFUSAL_TEXT), "path": ["refuse"]}

    def emergency(state: ChartState) -> dict:
        return {"answer": _declined(EMERGENCY_TEXT), "path": ["emergency"]}

    def answer(state: ChartState, *, runtime: Runtime[ChartContext]) -> dict:
        from langchain_core.messages import convert_to_openai_messages

        config = get_config()
        pid = resolve_session_patient(
            runtime=runtime, config=config, graph_patient_id=state.get("patient_id")
        )
        if not pid:
            return {
                "session_patient_id": None,
                "answer": _declined(MISSING_SESSION_PATIENT),
                "tool_calls": [],
                "contexts": [],
                "trajectory": [],
                "path": ["answer"],
            }
        result = invoke_chart_agent(agent, state["question"], pid, config=config)
        return {
            "session_patient_id": pid,
            "answer": answer_from_result(result),
            "tool_calls": agent_tool_calls(result["messages"]),
            "contexts": [
                str(m.content)
                for m in result["messages"]
                if getattr(m, "type", "") == "tool"
            ],
            "trajectory": convert_to_openai_messages(result["messages"]),
            "path": ["answer"],
        }

    def route_safety(state: ChartState) -> Literal["human_review", "__end__"]:
        return "human_review" if state["answer"].get("safety_event") else "__end__"

    def human_review(state: ChartState) -> dict:
        cites = state["answer"].get("citations") or []
        decision = interrupt(
            {
                "action": "file_safety_event",
                "patient_id": state.get("session_patient_id"),
                "summary": state["answer"].get("safety_event_summary")
                or state["answer"].get("answer"),
                "source_doc_id": cites[0]["doc_id"] if cites else "unknown",
                "instructions": 'Resume with {"type": "approve"} or {"type": "reject", "message": "why"}.',
            }
        )
        return {"review": decision, "path": ["human_review"]}

    def route_review(state: ChartState) -> Literal["file_event", "__end__"]:
        return (
            "file_event"
            if (state.get("review") or {}).get("type") == "approve"
            else "__end__"
        )

    def file_event(state: ChartState) -> dict:
        cites = state["answer"].get("citations") or []
        receipt = file_safety_event.invoke(
            {
                "patient_id": state.get("session_patient_id") or "unknown",
                "event_type": "possible patient-safety event",
                "summary": state["answer"].get("safety_event_summary")
                or state["answer"].get("answer"),
                "source_doc_id": cites[0]["doc_id"] if cites else "unknown",
            }
        )
        updated = {
            **state["answer"],
            "answer": f"{state['answer']['answer']}\n\n✅ {receipt}",
        }
        return {"answer": updated, "path": ["file_event"]}

    g = StateGraph(ChartState, input_schema=WorkflowInput, context_schema=ChartContext)
    g.add_node("mask_phi", mask_phi_node)
    g.add_node("classify", classify)
    g.add_node("refuse", refuse)
    g.add_node("emergency", emergency)
    g.add_node("answer", answer)
    g.add_node("human_review", human_review)
    g.add_node("file_event", file_event)
    g.add_edge(START, "mask_phi")
    g.add_edge("mask_phi", "classify")
    g.add_conditional_edges("classify", route_intent, ["refuse", "emergency", "answer"])
    g.add_edge("refuse", END)
    g.add_edge("emergency", END)
    g.add_conditional_edges("answer", route_safety, ["human_review", END])
    g.add_conditional_edges("human_review", route_review, ["file_event", END])
    g.add_edge("file_event", END)
    return g.compile(checkpointer=checkpointer, name=name)


# --------------------------------------------------------------------------------------------------
# Earlier variants, kept for the optional notebooks
# --------------------------------------------------------------------------------------------------


def build_rag_agent(
    config: RetrievalConfig = BASELINE,
    *,
    model=None,
    prompt: str | None = None,
    name: str = "chart_qa_rag",
):
    """Lab 1/3: one search tool + typed answer. `config` selects the retrieval pipeline."""
    model = model or get_model()
    return create_agent(
        model,
        tools=[make_search_tool(config)],
        system_prompt=prompt or system_prompt(config),
        response_format=answer_format(model),
        name=name,
    )


AGENT_RULES = """## Tools and escalation (agent version)
- Use `lookup_structured_record` for current medications, dated lab values and conditions; use
  `search_chart_notes` for narrative context. Prefer the structured record for "current" questions and
  cite it as [source: fhir/<id>.json#<resource id>].
- If you find a possible patient-safety event, call `file_safety_event` ONCE with a factual summary and
  the source doc_id. A human reviewer must approve it before it is filed. If the reviewer rejects it,
  do not retry; say it was not filed.
- When you have enough evidence, finish by calling the `ChartAnswer` tool with `disposition`,
  `answer`, `citations`, and `safety_event`. A plain-text final message is not the typed answer."""


def build_hitl_agent(
    config: RetrievalConfig = IMPROVED_V2,
    *,
    model=None,
    checkpointer=None,
    tool_call_limit: int = 8,
    name: str = "chart_qa_agent_hitl",
):
    """Lab 4: notes search + structured lookup + safety filing behind human approval, with PHI masking
    and a tool-call limit."""
    from langchain.agents.middleware import (
        HumanInTheLoopMiddleware,
        ToolCallLimitMiddleware,
    )

    from utils.phi import pii_middleware

    model = model or get_model()
    return create_agent(
        model,
        tools=[make_search_tool(config), lookup_structured_record, file_safety_event],
        system_prompt=system_prompt(config, AGENT_RULES),
        response_format=answer_format(model),
        middleware=[
            *pii_middleware(),
            ToolCallLimitMiddleware(run_limit=tool_call_limit, exit_behavior="end"),
            HumanInTheLoopMiddleware(interrupt_on={"file_safety_event": True}),
        ],
        context_schema=ChartContext,
        checkpointer=checkpointer,
        name=name,
    )


COORDINATOR_RULES = """## Coordinator (deep agent)
You have no record tools of your own except `file_safety_event`. Delegate with the `task` tool:
- `notes-researcher`: narrative chart notes (progress, discharge, consult, nursing notes, med/problem lists).
- `structured-lookup`: the structured record (current meds with dates, dated labs/vitals, conditions).
Always include the NH-#### patient ID and the exact question in each task description. For questions
that need both sources, delegate to both, then reconcile (newest dated source wins) and answer.
If any subagent reports 'SAFETY EVENT: yes', set safety_event=true with a factual summary, even if the
question did not ask about safety. Do not use the filesystem tools. Never make clinical decisions.
When you have enough evidence, finish by calling the `ChartAnswer` tool with `disposition`,
`answer`, `citations`, and `safety_event`."""


def deep_subagents(config: RetrievalConfig = IMPROVED_V2) -> list[SubAgent]:
    return [
        {
            "name": "notes-researcher",
            "description": "Searches one patient's narrative chart notes and returns cited findings with dates.",
            "system_prompt": (
                "You search ONE patient's chart notes with search_chart_notes (always pass the NH-#### ID). For summaries, search several times (the topic, the date, 'medication administration', 'event or incident') so every section of the relevant notes is covered. "
                "Return concise findings with dates, each with its [source: doc_id#section] tag and a short "
                "verbatim quote. End with a line 'SAFETY EVENT: yes - <what, when, doc_id>' or 'SAFETY EVENT: no'; a possible patient-safety event is any medication error, wrong dose, fall or near miss in the notes. Do not make clinical decisions."
            ),
            "tools": [make_search_tool(config)],
        },
        {
            "name": "structured-lookup",
            "description": "Queries one patient's structured record (MedicationStatement, Observation, Condition).",
            "system_prompt": (
                "You query ONE patient's structured record with lookup_structured_record. Return EVERY matching "
                "entry with its status, value, unit and date (all draws of a lab, not just the latest, so the caller "
                "can compare), each with its [source: fhir/...#id] tag."
            ),
            "tools": [lookup_structured_record],
        },
    ]


def build_deep_agent(
    config: RetrievalConfig = IMPROVED_V2,
    *,
    model=None,
    checkpointer=None,
    name: str = "chart_qa_deep_agent",
):
    """Lab 4 (second half): coordinator + one subagent per data source, HITL on safety filing."""
    from deepagents import create_deep_agent

    from utils.phi import pii_middleware

    model = model or get_model()
    return create_deep_agent(
        model=model,
        tools=[file_safety_event],
        system_prompt=system_prompt(config, COORDINATOR_RULES),
        subagents=deep_subagents(config),
        middleware=pii_middleware(),
        interrupt_on={"file_safety_event": True},
        response_format=answer_format(model),
        context_schema=ChartContext,
        checkpointer=checkpointer,
        name=name,
    )


# Studio graphs for `langgraph.json`. LangGraph resolves `module.__dict__[name]` and
# treats a zero-arg callable as a factory. These proxies stay in the module dict so
# `langgraph dev` can see them, and they compile on first call so importing builders
# (CI tests) does not construct an Ollama client or compile deepagents.
_STUDIO_GRAPHS: dict[str, object] = {}
_STUDIO_GRAPH_NAMES = ("rag_graph", "agent_graph", "workflow_graph", "deep_graph")
STUDIO_GRAPH_EXPORTS = {
    "chart_qa_rag": "rag_graph",
    "chart_qa_agent": "agent_graph",
    "chart_qa_workflow": "workflow_graph",
    "chart_qa_deep_agent": "deep_graph",
}


class _LazyStudioGraph:
    """Zero-arg factory LangGraph can load, plus attribute access for local checks."""

    def __init__(self, key: str):
        self._key = key

    def _compiled(self):
        return _studio_graphs()[self._key]

    def __call__(self):
        return self._compiled()

    def __getattr__(self, name: str):
        # Dunder lookups (inspect.signature, copy) must not compile the graph.
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._compiled(), name)


def compile_studio_graphs(
    *, model=None, agent=None, checkpointer=None
) -> dict[str, object]:
    """Compile the four `langgraph.json` graphs with the same wiring Studio uses.

    Pass a stub `model` in CI. Omit it to use `get_model()` (Ollama) for a local live smoke.
    """
    inner = agent or build_agent(model=model)
    return {
        "rag_graph": build_rag_graph(model=model),
        "agent_graph": with_entry_masking(
            inner, name="chart_qa_agent", input_schema=AgentInput
        ),
        "workflow_graph": build_workflow(
            agent=inner, model=model, checkpointer=checkpointer
        ),
        "deep_graph": with_entry_masking(
            build_deep_agent(IMPROVED_V2, model=model, checkpointer=checkpointer),
            name="chart_qa_deep_agent",
            input_schema=AgentInput,
        ),
    }


def _studio_graphs() -> dict[str, object]:
    if not _STUDIO_GRAPHS:
        _STUDIO_GRAPHS.update(compile_studio_graphs())
    return _STUDIO_GRAPHS


rag_graph = _LazyStudioGraph("rag_graph")
agent_graph = _LazyStudioGraph("agent_graph")
workflow_graph = _LazyStudioGraph("workflow_graph")
deep_graph = _LazyStudioGraph("deep_graph")
