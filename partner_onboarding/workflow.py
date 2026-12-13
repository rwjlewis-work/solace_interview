"""Deterministic synthetic partner payload validation and LangGraph review."""
from __future__ import annotations
import re
from datetime import date
from typing import Any, TypedDict
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

class OnboardingState(TypedDict, total=False):
    payload: dict[str, Any]
    validation: dict[str, Any]
    policy_matches: list[dict[str, str]]
    review: dict[str, Any]
    outcome: dict[str, Any]

POLICIES = [
 {"id":"DEMO-ONB-001","title":"Partner submission minimum fields","text":"A submission requires partner_id, submission_id, resource_type, resource_id, subject.reference, status, effectiveDateTime, and code.coding with system and code."},
 {"id":"DEMO-DQ-002","title":"Data-quality exception handling","text":"Missing required fields, invalid dates, unsupported resource types, and incomplete coded values are exceptions. Do not silently repair or accept them; return findings for correction and resubmission."},
 {"id":"DEMO-SEC-003","title":"Synthetic data and minimum necessary handling","text":"Use synthetic demonstration records only. Do not submit real patient information. Restrict review to fields needed to resolve the onboarding exception."},
]
REQUIRED=("partner_id","submission_id","resource_type","resource_id","subject","status","effectiveDateTime","code")
SUPPORTED={"Observation","Condition","Encounter"}

def validate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Narrow demo-contract validation; no model call and no FHIR conformance claim."""
    findings=[]
    if not isinstance(payload,dict):
        return {"valid":False,"findings":[{"code":"PAYLOAD_NOT_OBJECT","field":"$","message":"Payload must be a JSON object."}],"validator":"demo-contract-v1"}
    for field in REQUIRED:
        if field not in payload:
            findings.append({"code":"REQUIRED_FIELD_MISSING","field":field,"message":f"Required field '{field}' is missing."})
    for field in ("partner_id","submission_id","resource_type","resource_id","status"):
        if field in payload and (not isinstance(payload[field],str) or not payload[field].strip()):
            findings.append({"code":"FIELD_INVALID","field":field,"message":f"'{field}' must be a non-empty string."})
    if isinstance(payload.get("resource_type"),str) and payload["resource_type"] not in SUPPORTED:
        findings.append({"code":"RESOURCE_TYPE_UNSUPPORTED","field":"resource_type","message":"Demo supports Observation, Condition, and Encounter only."})
    subject=payload.get("subject")
    if isinstance(subject,dict) and (not isinstance(subject.get("reference"),str) or not subject.get("reference","").strip()):
        findings.append({"code":"REFERENCE_INVALID","field":"subject.reference","message":"subject.reference must be a non-empty string."})
    value=payload.get("effectiveDateTime")
    if value is not None:
        try:
            if not isinstance(value,str) or not re.match(r"^\d{4}-\d{2}-\d{2}(T.*)?$",value): raise ValueError()
            date.fromisoformat(value[:10])
        except ValueError:
            findings.append({"code":"DATETIME_INVALID","field":"effectiveDateTime","message":"effectiveDateTime must start with an ISO 8601 calendar date (YYYY-MM-DD)."})
    code=payload.get("code")
    coding=code.get("coding") if isinstance(code,dict) else None
    if not isinstance(coding,list) or not coding:
        findings.append({"code":"CODING_MISSING","field":"code.coding","message":"At least one code.coding entry is required."})
    else:
        for i,item in enumerate(coding):
            if not isinstance(item,dict) or not item.get("system") or not item.get("code"):
                findings.append({"code":"CODING_INCOMPLETE","field":f"code.coding[{i}]","message":"Each coding entry requires non-empty system and code."})
    return {"valid":not findings,"findings":findings,"validator":"demo-contract-v1"}

def retrieve_policies(findings):
    selected=[POLICIES[0]]
    if findings: selected.append(POLICIES[1])
    if not findings or any(x["field"].startswith("subject") for x in findings): selected.append(POLICIES[2])
    return [{"citation":p["id"]+" — "+p["title"],"text":p["text"]} for p in selected]

def validate_node(state): return {"validation":validate_payload(state["payload"])}
def policy_node(state): return {"policy_matches":retrieve_policies(state["validation"]["findings"])}
def review_node(state):
    decision=interrupt({"type":"partner_onboarding_review","partner_id":state["payload"].get("partner_id","unknown"),"submission_id":state["payload"].get("submission_id","unknown"),"validation":state["validation"],"policy_matches":state["policy_matches"],"instruction":"Review findings and cited demonstration policies. Approval does not override validation failures."})
    if not isinstance(decision,dict) or decision.get("decision") not in {"approve","reject"}:
        decision={"decision":"reject","reviewer":"invalid-or-missing","comment":"Valid explicit reviewer decision not supplied."}
    return {"review":decision}
def finalize_node(state):
    valid=state["validation"]["valid"]; approved=state["review"]["decision"]=="approve"
    status="REJECTED_BY_REVIEWER" if not approved else ("APPROVED_FOR_DEMO_ONBOARDING" if valid else "RETURNED_FOR_CORRECTION")
    return {"outcome":{"status":status,"accepted":bool(valid and approved),"partner_id":state["payload"].get("partner_id"),"submission_id":state["payload"].get("submission_id"),"finding_count":len(state["validation"]["findings"]),"reviewer":state["review"].get("reviewer","unspecified"),"comment":state["review"].get("comment",""),"policy_citations":[p["citation"] for p in state["policy_matches"]]}}

def build_onboarding_graph(checkpointer=None):
    g=StateGraph(OnboardingState)
    g.add_node("deterministic_validation",validate_node); g.add_node("cited_policy_retrieval",policy_node)
    g.add_node("human_approval",review_node); g.add_node("finalize",finalize_node)
    g.add_edge(START,"deterministic_validation"); g.add_edge("deterministic_validation","cited_policy_retrieval")
    g.add_edge("cited_policy_retrieval","human_approval"); g.add_edge("human_approval","finalize"); g.add_edge("finalize",END)
    return g.compile(checkpointer=checkpointer)
