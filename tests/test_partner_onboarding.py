import json, unittest
from pathlib import Path
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from partner_onboarding.workflow import build_onboarding_graph, retrieve_policies, validate_payload
ROOT=Path(__file__).resolve().parents[1]
def sample(n): return json.loads((ROOT/"examples"/n).read_text(encoding="utf-8"))
class ValidationTests(unittest.TestCase):
 def test_valid_payload_passes(self):
  r=validate_payload(sample("partner_payload_valid.json")); self.assertTrue(r["valid"]); self.assertEqual([],r["findings"])
 def test_invalid_payload_reports_multiple_findings(self):
  r=validate_payload(sample("partner_payload_invalid.json")); c={x["code"] for x in r["findings"]}
  self.assertFalse(r["valid"]); self.assertTrue({"REFERENCE_INVALID","DATETIME_INVALID","CODING_INCOMPLETE"}.issubset(c))
 def test_missing_required_field(self):
  p=sample("partner_payload_valid.json"); del p["submission_id"]
  self.assertIn("REQUIRED_FIELD_MISSING",{x["code"] for x in validate_payload(p)["findings"]})
 def test_unsupported_resource_type(self):
  p=sample("partner_payload_valid.json"); p["resource_type"]="MedicationRequest"
  self.assertIn("RESOURCE_TYPE_UNSUPPORTED",{x["code"] for x in validate_payload(p)["findings"]})
 def test_non_object_payload(self): self.assertFalse(validate_payload([])["valid"])
class PolicyTests(unittest.TestCase):
 def test_exception_retrieval_returns_cited_policy(self):
  p=retrieve_policies([{"code":"DATETIME_INVALID","field":"effectiveDateTime","message":"invalid date"}])
  self.assertTrue(any(x["citation"].startswith("DEMO-DQ-002") and x["text"] for x in p))
 def test_clean_submission_returns_synthetic_policy(self):
  self.assertTrue(any(x["citation"].startswith("DEMO-SEC-003") for x in retrieve_policies([])))
class GraphTests(unittest.TestCase):
 def run_review(self,payload,decision):
  g=build_onboarding_graph(InMemorySaver()); c={"configurable":{"thread_id":"test-"+decision+"-"+str(id(payload))}}
  s=g.invoke({"payload":payload},c); self.assertTrue(s.get("__interrupt__"))
  return g.invoke(Command(resume={"decision":decision,"reviewer":"test-reviewer","comment":"automated test"}),c)
 def test_valid_payload_approved(self):
  s=self.run_review(sample("partner_payload_valid.json"),"approve")
  self.assertEqual("APPROVED_FOR_DEMO_ONBOARDING",s["outcome"]["status"]); self.assertTrue(s["outcome"]["accepted"])
 def test_invalid_payload_approval_does_not_bypass_validation(self):
  s=self.run_review(sample("partner_payload_invalid.json"),"approve")
  self.assertEqual("RETURNED_FOR_CORRECTION",s["outcome"]["status"]); self.assertFalse(s["outcome"]["accepted"])
 def test_rejection_is_recorded(self):
  s=self.run_review(sample("partner_payload_valid.json"),"reject")
  self.assertEqual("REJECTED_BY_REVIEWER",s["outcome"]["status"]); self.assertFalse(s["outcome"]["accepted"])
if __name__=="__main__": unittest.main()
