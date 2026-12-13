# Partner onboarding demonstration evidence

## Test inventory
| Test | Evidence |
|---|---|
| Valid payload | test_valid_payload_passes checks the sample against the demo contract. |
| Invalid payload | test_invalid_payload_reports_multiple_findings checks reference, date, and coding exceptions. |
| Required field | test_missing_required_field checks a missing submission ID. |
| Unsupported resource | test_unsupported_resource_type checks unsupported demo resource types. |
| Invalid JSON shape | test_non_object_payload rejects an array as a submission object. |
| Policy citations | test_exception_retrieval_returns_cited_policy and test_clean_submission_returns_synthetic_policy check stable local citations and text. |
| Human approval | test_valid_payload_approved checks interrupt/resume and accepted outcome. |
| Validation cannot be overridden | test_invalid_payload_approval_does_not_bypass_validation ensures invalid input is returned for correction after approve. |
| Human rejection | test_rejection_is_recorded checks rejection as final disposition. |

## Evaluation method
Evaluation is deterministic and assertion-based, not an LLM-judge score. The suite contains nine tests across validation, policy retrieval, and graph review behavior. A passing run means the demo contract and expected state transitions passed in that environment. It does not establish FHIR conformance, clinical correctness, security effectiveness, operational performance, or production readiness.

Run locally and capture the actual result:
    .venv\Scripts\python.exe -m unittest discover -s tests -v

No pass/fail result is pre-populated; results depend on executing the suite against the checked-out branch and installed dependency versions.
