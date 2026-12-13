"""Deterministic synthetic partner payload validation and cited policy retrieval."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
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
            if not isinstance(value, str) or not re.match(r"^\d{4}-\d{2}-\d{2}(T.*)?$", value):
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
                    sections.append({"source": path.name, "title": title, "section": heading, "text": "\n".join(body).strip()})
                heading = line[3:].strip()
                body = []
            elif line.strip() and not line.startswith("<!--"):
                body.append(line.strip())
        if body:
            sections.append({"source": path.name, "title": title, "section": heading, "text": "\n".join(body).strip()})
    return sections


class LocalPolicyRetriever(BaseRetriever):
    """LangChain retriever interface over the local fictional policy corpus."""

    policy_dir: str = str(DEFAULT_POLICY_DIR)
    top_k: int = 3

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        docs = _policy_sections(Path(self.policy_dir))
        terms = [t.lower() for t in TOKEN_RE.findall(query)]
        qcounts = Counter(terms)
        scored = []
        for doc in docs:
            haystack = (doc["title"] + " " + doc["section"] + " " + doc["text"]).lower()
            counts = Counter(t.lower() for t in TOKEN_RE.findall(haystack))
            score = sum(min(qcount, counts[term]) for term, qcount in qcounts.items())
            if score:
                scored.append((score, doc))
        scored.sort(key=lambda item: (-item[0], item[1]["source"], item[1]["section"]))
        results = []
        for score, doc in scored[:self.top_k]:
            slug = re.sub(r"[^a-z0-9]+", "-", doc["section"].lower()).strip("-")
            citation = f"{Path(doc['source']).stem.upper()}#{slug}"
            results.append(Document(
                page_content=doc["text"],
                metadata={
                    "citation": citation,
                    "source": doc["source"],
                    "title": doc["title"],
                    "section": doc["section"],
                    "score": score,
                },
            ))
        return results


def retrieve_policies(findings: list[dict[str, str]], policy_dir: Path | None = None, top_k: int = 3) -> list[dict[str, Any]]:
    """Retrieve ranked local policy passages through LangChain's BaseRetriever interface."""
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

