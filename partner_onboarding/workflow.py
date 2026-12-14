"""Deterministic synthetic partner payload validation, cited policy retrieval, and LangGraph review."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY_DIR = ROOT / "policy_docs"


class OnboardingState(TypedDict, total=False):
    payload: dict[str, Any]
    validation: dict[str, Any]
    policy_matches: list[dict[str, Any]]
    review: dict[str, Any]
    outcome: dict[str, Any]


VALIDATOR_VERSION = "demo-contract-v2"
SUPPORTED_RESOURCE_TYPES = ("Observation", "Condition", "Encounter")
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]+", re.I)
# Extended ISO 8601 only: calendar date, or date-time with T and optional zone.
_ISO8601_EXTENDED = re.compile(
    r"^\d{4}-\d{2}-\d{2}"
    r"(?:T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?)?$"
)
_SUBJECT_REFERENCE = re.compile(r"^Patient/[A-Za-z0-9][A-Za-z0-9._-]*$")


def _term_hits(counts: Counter, term: str) -> int:
    """Exact token hits, then a conservative English plural fallback (date/dates)."""
    hits = counts[term]
    if hits:
        return hits
    if term.endswith("s") and len(term) > 3:
        return counts[term[:-1]]
    return counts[term + "s"]


def _nonempty_str(value: str) -> str:
    if not value.strip():
        raise ValueError("must be a non-empty string")
    return value.strip()


NonEmptyStr = Annotated[str, AfterValidator(_nonempty_str)]


def _parse_iso8601_timestamp(value: str) -> str:
    """Accept a complete extended ISO 8601 date or timestamp, including Z offsets."""
    text = value.strip()
    if not text or _ISO8601_EXTENDED.fullmatch(text) is None:
        raise ValueError(
            "effectiveDateTime must be a complete ISO 8601 date or timestamp"
        )
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(
            "effectiveDateTime must be a complete ISO 8601 date or timestamp"
        ) from exc
    return text


def _parse_subject_reference(value: str) -> str:
    """Require a Patient/<id> reference with a safe identifier token."""
    text = _nonempty_str(value)
    if _SUBJECT_REFERENCE.fullmatch(text) is None:
        raise ValueError("subject.reference must be Patient/<id>")
    return text


class SubjectV2(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)
    reference: Annotated[str, AfterValidator(_parse_subject_reference)]


class CodingV2(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)
    system: NonEmptyStr
    code: NonEmptyStr


class CodeV2(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)
    coding: list[CodingV2] = Field(min_length=1)


class PartnerSubmissionV2(BaseModel):
    """Demo contract v2: nested objects, non-null required fields, string coding, full timestamps."""

    model_config = ConfigDict(extra="allow", strict=True)
    partner_id: NonEmptyStr
    submission_id: NonEmptyStr
    resource_type: Literal["Observation", "Condition", "Encounter"]
    resource_id: NonEmptyStr
    subject: SubjectV2
    status: NonEmptyStr
    effectiveDateTime: Annotated[str, AfterValidator(_parse_iso8601_timestamp)]
    code: CodeV2


def _field_path(loc: tuple[Any, ...]) -> str:
    parts: list[str] = []
    for item in loc:
        if isinstance(item, int):
            if parts:
                parts[-1] = f"{parts[-1]}[{item}]"
            else:
                parts.append(f"[{item}]")
        else:
            parts.append(str(item))
    return ".".join(parts) or "$"


def _map_validation_error(err: Mapping[str, Any]) -> dict[str, str]:
    loc = tuple(err.get("loc") or ())
    field = _field_path(loc)
    etype = err.get("type", "")
    head = loc[0] if loc else None
    incoming = err.get("input")

    if head == "effectiveDateTime":
        return {
            "code": "DATETIME_INVALID",
            "field": "effectiveDateTime",
            "message": "effectiveDateTime must be a complete ISO 8601 date or timestamp.",
        }
    if head == "resource_type":
        if etype == "missing":
            return {
                "code": "REQUIRED_FIELD_MISSING",
                "field": "resource_type",
                "message": "Required field 'resource_type' is missing.",
            }
        if etype == "literal_error" and isinstance(incoming, str) and incoming.strip():
            allowed = (
                ", ".join(SUPPORTED_RESOURCE_TYPES[:-1])
                + f", and {SUPPORTED_RESOURCE_TYPES[-1]}"
            )
            return {
                "code": "RESOURCE_TYPE_UNSUPPORTED",
                "field": "resource_type",
                "message": f"Demo supports {allowed} only.",
            }
        return {
            "code": "FIELD_INVALID",
            "field": "resource_type",
            "message": "'resource_type' must be a non-empty string.",
        }
    if head == "subject":
        if etype == "missing" and loc == ("subject",):
            return {
                "code": "REQUIRED_FIELD_MISSING",
                "field": "subject",
                "message": "Required field 'subject' is missing.",
            }
        if len(loc) == 1:
            return {
                "code": "FIELD_INVALID",
                "field": "subject",
                "message": "subject must be an object with a non-empty reference.",
            }
        return {
            "code": "REFERENCE_INVALID",
            "field": field,
            "message": "subject.reference must be Patient/<id>.",
        }
    if head == "code":
        if etype == "missing" and loc == ("code",):
            return {
                "code": "REQUIRED_FIELD_MISSING",
                "field": "code",
                "message": "Required field 'code' is missing.",
            }
        indexed = any(isinstance(item, int) for item in loc)
        if indexed or ("coding" in loc and loc[-1] in {"system", "code"}):
            return {
                "code": "CODING_INCOMPLETE",
                "field": field,
                "message": "Each coding entry requires non-empty string system and code.",
            }
        return {
            "code": "CODING_MISSING",
            "field": "code.coding",
            "message": "At least one code.coding entry is required.",
        }
    if etype == "missing":
        name = str(head)
        return {
            "code": "REQUIRED_FIELD_MISSING",
            "field": name,
            "message": f"Required field '{name}' is missing.",
        }
    name = str(head or field)
    return {
        "code": "FIELD_INVALID",
        "field": name,
        "message": f"'{name}' must be a non-empty string.",
    }


def validate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Narrow demo-contract v2 validation via Pydantic; no model call and no FHIR conformance claim."""
    if not isinstance(payload, dict):
        return {
            "valid": False,
            "findings": [
                {
                    "code": "PAYLOAD_NOT_OBJECT",
                    "field": "$",
                    "message": "Payload must be a JSON object.",
                }
            ],
            "validator": VALIDATOR_VERSION,
        }
    try:
        PartnerSubmissionV2.model_validate(payload)
    except ValidationError as exc:
        return {
            "valid": False,
            "findings": [_map_validation_error(err) for err in exc.errors()],
            "validator": VALIDATOR_VERSION,
        }
    return {"valid": True, "findings": [], "validator": VALIDATOR_VERSION}


_POLICY_CORPUS_CACHE: dict[str, list[dict[str, str]]] = {}

NO_RELEVANT_POLICY_TEXT = (
    "No relevant policy passage was found by lexical token-overlap ranking. "
    "This retriever reuses a cached local Markdown corpus and scores keyword overlap only; "
    "it is not semantic or vector RAG. A zero-overlap result is not evidence that no policy exists."
)


def _policy_sections(policy_dir: Path) -> list[dict[str, str]]:
    """Load local Markdown policy sections; citation IDs come from heading anchors."""
    sections = []
    for path in sorted(policy_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = path.stem.replace("_", " ").title()
        heading = title
        body: list[str] = []
        for line in text.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
            elif line.startswith("## "):
                if body:
                    sections.append(
                        {
                            "source": path.name,
                            "title": title,
                            "section": heading,
                            "text": "\n".join(body).strip(),
                        }
                    )
                heading = line[3:].strip()
                body = []
            elif line.strip() and not line.startswith("<!--"):
                body.append(line.strip())
        if body:
            sections.append(
                {
                    "source": path.name,
                    "title": title,
                    "section": heading,
                    "text": "\n".join(body).strip(),
                }
            )
    return sections


def _policy_corpus_fingerprint(policy_dir: Path) -> str:
    """Hash policy Markdown names and contents so an edit is visible without a process restart."""
    hasher = hashlib.sha1()
    paths = sorted(policy_dir.glob("*.md")) if policy_dir.exists() else []
    hasher.update(str(len(paths)).encode())
    for path in paths:
        hasher.update(path.name.encode())
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()[:12]


def invalidate_policy_cache(policy_dir: Path | None = None) -> None:
    """Drop cached policy sections after a document edit.

    Retrieval already re-reads files when the content fingerprint changes. Call this to
    force a reload even if a caller wants to discard the in-memory parse immediately.
    """
    if policy_dir is None:
        _POLICY_CORPUS_CACHE.clear()
        return
    prefix = str(policy_dir.resolve()) + "|"
    for key in [cached for cached in _POLICY_CORPUS_CACHE if cached.startswith(prefix)]:
        _POLICY_CORPUS_CACHE.pop(key, None)


def _cached_policy_sections(policy_dir: Path) -> list[dict[str, str]]:
    """Parse a policy directory once per content fingerprint; later retrievals reuse it."""
    resolved = str(policy_dir.resolve())
    key = f"{resolved}|{_policy_corpus_fingerprint(policy_dir)}"
    cached = _POLICY_CORPUS_CACHE.get(key)
    if cached is None:
        prefix = resolved + "|"
        for stale in [item for item in _POLICY_CORPUS_CACHE if item.startswith(prefix)]:
            _POLICY_CORPUS_CACHE.pop(stale, None)
        cached = _policy_sections(policy_dir)
        _POLICY_CORPUS_CACHE[key] = cached
    return cached


def _no_relevant_policy_document(query: str) -> Document:
    return Document(
        page_content=NO_RELEVANT_POLICY_TEXT,
        metadata={
            "citation": "NO_RELEVANT_POLICY#lexical-overlap",
            "source": "no_relevant_policy",
            "title": "No relevant policy",
            "section": "Lexical overlap produced no matches",
            "score": 0,
            "no_relevant_policy": True,
            "query": query,
        },
    )


class LocalPolicyRetriever(BaseRetriever):
    """Lexical token-overlap retriever over a cached local Markdown corpus. Not semantic RAG."""

    policy_dir: str = str(DEFAULT_POLICY_DIR)
    top_k: int = 3

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        docs = _cached_policy_sections(Path(self.policy_dir))
        terms = [t.lower() for t in TOKEN_RE.findall(query)]
        qcounts = Counter(terms)
        scored = []
        for doc in docs:
            haystack = (doc["title"] + " " + doc["section"] + " " + doc["text"]).lower()
            counts = Counter(t.lower() for t in TOKEN_RE.findall(haystack))
            score = sum(
                min(qcount, _term_hits(counts, term))
                for term, qcount in qcounts.items()
            )
            if score:
                scored.append((score, doc))
        if not scored:
            return [_no_relevant_policy_document(query)]
        scored.sort(key=lambda item: (-item[0], item[1]["source"], item[1]["section"]))
        results = []
        for score, doc in scored[: self.top_k]:
            slug = re.sub(r"[^a-z0-9]+", "-", doc["section"].lower()).strip("-")
            citation = f"{Path(doc['source']).stem.upper()}#{slug}"
            results.append(
                Document(
                    page_content=doc["text"],
                    metadata={
                        "citation": citation,
                        "source": doc["source"],
                        "title": doc["title"],
                        "section": doc["section"],
                        "score": score,
                        "no_relevant_policy": False,
                    },
                )
            )
        return results


def retrieve_policies(
    findings: list[dict[str, str]], policy_dir: Path | None = None, top_k: int = 3
) -> list[dict[str, Any]]:
    """Retrieve ranked local policy passages by lexical overlap. Not semantic RAG."""
    query = " ".join(
        f.get("code", "") + " " + f.get("field", "") + " " + f.get("message", "")
        for f in findings
    )
    if not query.strip():
        query = "partner submission onboarding data quality synthetic data review"
    retriever = LocalPolicyRetriever(
        policy_dir=str(policy_dir or DEFAULT_POLICY_DIR),
        top_k=top_k,
    )
    return [
        {
            "citation": doc.metadata["citation"],
            "source": doc.metadata["source"],
            "title": doc.metadata["title"],
            "section": doc.metadata["section"],
            "score": doc.metadata["score"],
            "text": doc.page_content,
        }
        for doc in retriever.invoke(query)
    ]


def validate_submission(state: OnboardingState) -> dict[str, Any]:
    payload = state.get("payload")
    if payload is None:
        payload = {}
    return {"validation": validate_payload(payload)}


def retrieve_policy_matches(state: OnboardingState) -> dict[str, Any]:
    findings = (state.get("validation") or {}).get("findings") or []
    return {"policy_matches": retrieve_policies(findings)}


def human_review(state: OnboardingState) -> dict[str, Any]:
    """Pause for an explicit reviewer decision; resume payload is stored as review state."""
    decision = interrupt(
        {
            "payload": state.get("payload"),
            "validation": state.get("validation"),
            "policy_matches": state.get("policy_matches"),
            "instructions": (
                'Resume with {"decision": "approve"|"reject", "reviewer": "<id>", "comment": "<text>"}.'
            ),
        }
    )
    if not isinstance(decision, dict):
        decision = {"decision": decision}
    return {"review": decision}


def route_review(state: OnboardingState) -> Literal["approved", "rejected", "returned"]:
    """Approval cannot override failed validation; rejection always records the reviewer decision."""
    review = state.get("review") or {}
    decision = str(review.get("decision") or "").strip().lower()
    if decision == "reject":
        return "rejected"
    valid = bool((state.get("validation") or {}).get("valid"))
    if decision == "approve" and valid:
        return "approved"
    return "returned"


def _outcome(status: str, accepted: bool, state: OnboardingState) -> dict[str, Any]:
    review = state.get("review") or {}
    return {
        "outcome": {
            "status": status,
            "accepted": accepted,
            "reviewer": review.get("reviewer"),
            "comment": review.get("comment") or "",
            "decision": review.get("decision"),
        }
    }


def approved(state: OnboardingState) -> dict[str, Any]:
    return _outcome("APPROVED_FOR_DEMO_ONBOARDING", True, state)


def rejected(state: OnboardingState) -> dict[str, Any]:
    return _outcome("REJECTED_BY_REVIEWER", False, state)


def returned(state: OnboardingState) -> dict[str, Any]:
    return _outcome("RETURNED_FOR_CORRECTION", False, state)


def build_onboarding_graph(checkpointer=None):
    """Compile validate → retrieve → human review → approve/reject/return outcome."""
    graph = StateGraph(OnboardingState)
    graph.add_node("validate", validate_submission)
    graph.add_node("retrieve", retrieve_policy_matches)
    graph.add_node("human_review", human_review)
    graph.add_node("approved", approved)
    graph.add_node("rejected", rejected)
    graph.add_node("returned", returned)
    graph.add_edge(START, "validate")
    graph.add_edge("validate", "retrieve")
    graph.add_edge("retrieve", "human_review")
    graph.add_conditional_edges(
        "human_review",
        route_review,
        ["approved", "rejected", "returned"],
    )
    graph.add_edge("approved", END)
    graph.add_edge("rejected", END)
    graph.add_edge("returned", END)
    return graph.compile(checkpointer=checkpointer)
