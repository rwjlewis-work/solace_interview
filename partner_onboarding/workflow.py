"""Deterministic synthetic partner payload validation and cited policy retrieval."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY_DIR = ROOT / "policy_docs"


class OnboardingState(TypedDict, total=False):
    payload: dict[str, Any]
    validation: dict[str, Any]
    policy_matches: list[dict[str, Any]]
    review: dict[str, Any]
    outcome: dict[str, Any]


REQUIRED = ("partner_id", "submission_id", "resource_type", "resource_id", "subject", "status", "effectiveDateTime", "code")
SUPPORTED = {"Observation", "Condition", "Encounter"}
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]+", re.I)


def validate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Narrow demo-contract validation; no model call and no FHIR conformance claim."""
    findings = []
    if not isinstance(payload, dict):
        return {"valid": False, "findings": [{"code": "PAYLOAD_NOT_OBJECT", "field": "$", "message": "Payload must be a JSON object."}], "validator": "demo-contract-v1"}
    for field in REQUIRED:
        if field not in payload:
            findings.append({"code": "REQUIRED_FIELD_MISSING", "field": field, "message": f"Required field '{field}' is missing."})
    for field in ("partner_id", "submission_id", "resource_type", "resource_id", "status"):
        if field in payload and (not isinstance(payload[field], str) or not payload[field].strip()):
            findings.append({"code": "FIELD_INVALID", "field": field, "message": f"'{field}' must be a non-empty string."})
    if isinstance(payload.get("resource_type"), str) and payload["resource_type"] not in SUPPORTED:
        findings.append({"code": "RESOURCE_TYPE_UNSUPPORTED", "field": "resource_type", "message": "Demo supports Observation, Condition, and Encounter only."})
    subject = payload.get("subject")
    if isinstance(subject, dict) and (not isinstance(subject.get("reference"), str) or not subject.get("reference", "").strip()):
        findings.append({"code": "REFERENCE_INVALID", "field": "subject.reference", "message": "subject.reference must be a non-empty string."})
    value = payload.get("effectiveDateTime")
    if value is not None:
        try:
            if not isinstance(value, str) or not re.match(r"^\\d{4}-\\d{2}-\\d{2}(T.*)?$", value):
                raise ValueError()
            from datetime import date
            date.fromisoformat(value[:10])
        except ValueError:
            findings.append({"code": "DATETIME_INVALID", "field": "effectiveDateTime", "message": "effectiveDateTime must start with an ISO 8601 calendar date (YYYY-MM-DD)."})
    code = payload.get("code")
    coding = code.get("coding") if isinstance(code, dict) else None
    if not isinstance(coding, list) or not coding:
        findings.append({"code": "CODING_MISSING", "field": "code.coding", "message": "At least one code.coding entry is required."})
    else:
        for i, item in enumerate(coding):
            if not isinstance(item, dict) or not item.get("system") or not item.get("code"):
                findings.append({"code": "CODING_INCOMPLETE", "field": f"code.coding[{i}]", "message": "Each coding entry requires non-empty system and code."})
    return {"valid": not findings, "findings": findings, "validator": "demo-contract-v1"}


def _policy_sections(policy_dir: Path) -> list[dict[str, str]]:
    """Load local Markdown policy sections; citation IDs come from heading anchors."""
    sections = []
    for path in sorted(policy_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = path.stem.replace("_", " ").title()
        heading = title
        body = []
        for line in text.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
            elif line.startswith("## "):
                if body:
                    sections.append({"source": path.name, "title": title, "section": heading, "text": "\\n".join(body).strip()})
                heading = line[3:].strip()
                body = []
            elif line.strip() and not line.startswith("<!--"):
                body.append(line.strip())
        if body:
            sections.append({"source": path.name, "title": title, "section": heading, "text": "\\n".join(body).strip()})
    return sections


def retrieve_policies(findings: list[dict[str, str]], policy_dir: Path | None = None, top_k: int = 3) -> list[dict[str, Any]]:
    """Retrieve actual local policy passages using deterministic lexical relevance ranking."""
    policy_dir = Path(policy_dir) if policy_dir else DEFAULT_POLICY_DIR
    docs = _policy_sections(policy_dir)
    query = " ".join([f.get("code", "") + " " + f.get("field", "") + " " + f.get("message", "") for f in findings])
    if not query.strip():
        query = "partner submission onboarding data quality synthetic data review"
    terms = [t.lower() for t in TOKEN_RE.findall(query)]
    qcounts = Counter(terms)
    scored = []
    for doc in docs:
        haystack = (doc["title"] + " " + doc["section"] + " " + doc["text"]).lower()
        tokens = [t.lower() for t in TOKEN_RE.findall(haystack)]
        counts = Counter(tokens)
        score = sum(min(qcount, counts[term]) for term, qcount in qcounts.items())
        if score:
            scored.append((score, doc))
    scored.sort(key=lambda item: (-item[0], item[1]["source"], item[1]["section"]))
    results = []
    for score, doc in scored[:top_k]:
        slug = re.sub(r"[^a-z0-9]+", "-", doc["section"].lower()).strip("-")
        results.append({
            "citation": f"{Path(doc['source']).stem.upper()}#{slug}",
            "source": doc["source"],
            "title": doc["title"],
            "section": doc["section"],
            "score": score,
            "text": doc["text"],
        })
    return results


def validate_node(state):
    return {"validation": validate_payload(state["payload"])}


def policy_node(state):
    return {"policy_matches": retrieve_policies(state["validation"]["findings"])}


def review_node(state):
    decision = interrupt({
        "type": "partner_onboarding_review",
        "partner_id": state["payload"].get("partner_id", "unknown"),
        "submission_id": state["payload"].get("submission_id", "unknown"),
        "validation": state["validation"],
        "policy_matches": state["policy_matches"],
        "instruction": "Review validation findings and retrieved policy passages with citations. Approval does not override validation failures.",
    })
    if not isinstance(decision, dict) or decision.get("decision") not in {"approve", "reject"}:
        decision = {"decision": "reject", "reviewer": "invalid-or-missing", "comment": "Valid explicit reviewer decision not supplied."}
    return {"review": decision}


def finalize_node(state):
    valid = state["validation"]["valid"]
    approved = state["review"]["decision"] == "approve"
    status = "REJECTED_BY_REVIEWER" if not approved else ("APPROVED_FOR_DEMO_ONBOARDING" if valid else "RETURNED_FOR_CORRECTION")
    return {"outcome": {
        "status": status, "accepted": bool(valid and approved),
        "partner_id": state["payload"].get("partner_id"),
        "submission_id": state["payload"].get("submission_id"),
        "finding_count": len(state["validation"]["findings"]),
        "reviewer": state["review"].get("reviewer", "unspecified"),
        "comment": state["review"].get("comment", ""),
        "policy_citations": [p["citation"] for p in state["policy_matches"]],
    }}


def build_onboarding_graph(checkpointer=None):
    graph = StateGraph(OnboardingState)
    graph.add_node("deterministic_validation", validate_node)
    graph.add_node("cited_policy_retrieval", policy_node)
    graph.add_node("human_approval", review_node)
    graph.add_node("finalize", finalize_node)
    graph.add_edge(START, "deterministic_validation")
    graph.add_edge("deterministic_validation", "cited_policy_retrieval")
    graph.add_edge("cited_policy_retrieval", "human_approval")
    graph.add_edge("human_approval", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)
