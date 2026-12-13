# Partner onboarding demonstration evidence

## Test inventory
| Test | Evidence |
|---|---|
| Valid / invalid submissions | Deterministic contract validation checks required fields, resource types, subject references, dates, and coded values. |
| Document-backed policy retrieval | Searches the local Markdown corpus, ranks passages against exception codes/fields/messages, and returns the excerpt, filename, section, score, and stable citation ID. |
| Human approval / rejection | LangGraph pauses at a human interrupt and resumes with the explicit reviewer decision. |
| Validation cannot be overridden | An approval decision does not accept a payload with validation failures. |
| Process restart | A test closes the first SQLite checkpointer, opens a new checkpointer and graph instance against the same database, and resumes the pending thread. |

## Evaluation method
The test suite is deterministic and assertion-based; it does not use an LLM judge and does not require Ollama. It checks the example contract, retrieval ranking and citations, expected graph state transitions, and durable checkpoint recovery. A passing run is evidence only for these tests in that environment. It does not establish semantic retrieval quality at scale, FHIR conformance, clinical correctness, security effectiveness, operational performance, or production readiness.

Run locally:
    .venv\Scripts\python.exe -m unittest discover -s tests -v

## Durable pause / restart / resume demonstration
Use two separate CMD windows or terminate the first process after it pauses.

1. Start and persist the interrupt:
    .venv\Scripts\python.exe scripts\run_partner_onboarding.py --mode start --payload examples\partner_payload_invalid.json
2. Copy the printed THREAD_ID. The process exits while the review is pending.
3. In a new process, resume the same thread:
    .venv\Scripts\python.exe scripts\run_partner_onboarding.py --mode resume --thread-id <THREAD_ID> --decision approve --reviewer demo-reviewer --comment "Reviewed after process restart"
4. The final outcome should be RETURNED_FOR_CORRECTION for the invalid fixture, even though the reviewer selected approve.

The default database is .local\partner_onboarding_checkpoints.sqlite3. It is local application state, is excluded from Git, and must be protected from unauthorized modification. Use a separate database path for isolated runs with --db.

## What the evidence does not establish
- The policy corpus is a small fictional Markdown corpus. Retrieval is deterministic lexical ranking, not vector/semantic retrieval, and policy text is not an authoritative DHA source.
- Identifier masking in the chart workflow is demonstration-level regex and roster matching. It is not HIPAA-compliant de-identification and not a production privacy control.
- Safety-event filing writes to an in-memory collection. It does not demonstrate durable incident history, reporting-system integration, or an enterprise audit trail. Production requires an authenticated incident-management or clinical safety-reporting system with audit history and access controls.
- The checkpoint test proves recovery across two checkpointer/graph instances in one test process; the CLI procedure demonstrates the corresponding separate-process use. Do not claim multi-user concurrency, distributed persistence, high availability, or production database characteristics.
- The comparison in docs/INTEGRATION_SEAM_COMPARISON.md is a qualitative architecture comparison, not a benchmark or measured LOC study.
