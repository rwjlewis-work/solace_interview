# Partner onboarding demonstration evidence

## Test inventory
| Test | Evidence |
|---|---|
| Valid / invalid submissions | Deterministic contract validation checks required fields, resource types, subject references, dates, and coded values. |
| Document-backed policy retrieval | Searches the local Markdown corpus, ranks passages against exception codes/fields/messages, and returns the excerpt, filename, section, score, and stable citation ID. |
| Human approval / rejection | LangGraph pauses at a human interrupt and resumes with the explicit reviewer decision. |
| Validation cannot be overridden | An approval decision does not accept a payload with validation failures. |
| Process restart | A test closes the first SQLite checkpointer, opens a new checkpointer and graph instance against the same database, and resumes the pending thread. |
| Patient-context enforcement | Session patient ID wins over a tool argument; missing host session ID fails closed; structured lookup does not return another patient's medications. Host invoke `context.patient_id` wins over graph input; `configurable.patient_id` is not identity; with `LABS_TRUST_GRAPH_PATIENT_INPUT=0`, graph input alone is not a session identity. |
| Entry masking on exposed graphs | `langgraph.json` registers four chart graphs; RAG and workflow start at `mask_phi`; the agent/deep wrapper masks identifiers before the inner graph runs. |
| Retrieval after source updates | Chart-index identity includes a fingerprint of retrievable files; content edits change the fingerprint even when file count is unchanged; `rebuild=True` bypasses the in-process cache. |
| Safety-event approval / rejection | Stubbed chart workflow pauses before filing; approve appends one in-memory event; reject leaves the log empty. Filing is process-local, not a durable incident system. |
| Studio graph smoke | `compile_studio_graphs` builds all four `langgraph.json` exports with a stub chat model; each starts at `mask_phi`; the workflow refuse path and agent wrapper invoke. A live test loads the real Ollama/deep-agent exports when those dependencies are present. |

## Evaluation method
The test suite is deterministic and assertion-based; it does not use an LLM judge and does not require Ollama or Chroma. Chart-Q&A graph tests compile with stub models/agents. A passing run is evidence only for these tests in that environment. It does not establish semantic retrieval quality at scale, FHIR conformance, clinical correctness, security effectiveness, operational performance, or production readiness.

Run locally:
    .venv\Scripts\python.exe -m unittest discover -s tests -v

The GitHub Actions workflow runs that suite on Ubuntu with Python 3.11. It does not start Ollama or Chroma.

## Windows 11 live smoke (not GitHub Actions)
Ubuntu CI does not verify Windows 11 installation, Ollama model availability or invocation, Chroma persistence and retrieval, model-generated answers and citations, or LangGraph Studio.

On a Windows 11 workstation after `setup_windows.bat`, with Ollama running:
    windows_smoke.bat

That procedure pins local `ollama:` specs for the process (it does not rewrite `.env`), checks Python 3.11 and the configured Ollama chat/embedding models, builds or reuses `.chroma/`, retrieves NH-1042 passages, runs one live `rag_answer` with citations plus one `chart_qa_workflow` invoke, and compiles the four Studio graphs. It does not start `langgraph dev`. Studio UI remains a manual step:
    uv run langgraph dev

Do not treat a CI green check as substitute evidence for this procedure. Do not claim a passing smoke until the script has been run on the target machine. A passing smoke is evidence only for that machine, those models, and that run.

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
- Patient binding is not login, SSO, or chart authorization. Tests show the model cannot override a host session ID. They do not show that the caller is an authenticated user who is allowed to open that chart. Production must derive the session patient from server-side identity and authorization.
- Safety-event filing writes to an in-memory collection. It does not demonstrate durable incident history, reporting-system integration, or an enterprise audit trail. Production requires an authenticated incident-management or clinical safety-reporting system with audit history and access controls.
- The checkpoint test proves recovery across two checkpointer/graph instances in one test process; the CLI procedure demonstrates the corresponding separate-process use. Do not claim multi-user concurrency, distributed persistence, high availability, or production database characteristics.
- The comparison in docs/INTEGRATION_SEAM_COMPARISON.md is a qualitative architecture comparison, not a benchmark or measured LOC study.
- Ubuntu CI does not start Ollama or Chroma and does not verify Windows 11 install, live model answers, Chroma persistence, or LangGraph Studio. `windows_smoke.bat` is a separate workstation procedure; it is not claimed until executed.
