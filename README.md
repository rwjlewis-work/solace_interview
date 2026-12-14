# DHA EIDS / DxP — local intelligent automation and partner onboarding demo

> Synthetic-data notice: all partner identifiers, patient references, payloads, records, and demonstration policies are fictional. Never enter real patient information. This is not a clinical tool or production DxP component.

This repository adapts a LangChain/LangGraph clinical-policy assistant workshop into a local demonstration of selected DHA EIDS Data Exchange Platform (DxP) Focus Area 4 — Intelligent Automation and Partner Enablement patterns. It combines grounded clinical-policy Q&A with a synthetic partner onboarding and data-quality exception workflow.

## Mission fit and scope
The EIDS DxP AOI #02 describes sustaining mission-essential Data Exchange Services (DES) and Access Control Services Data Access Layer (ACS-DAL) while modernizing a partner-connected Military Health System data exchange environment toward scalable, cloud-native, API-driven, standards-based services.

What this repository demonstrates: local LangChain retrieval/tool patterns; LangGraph stateful routing and human review; deterministic validation of a small synthetic partner payload contract; local cited-policy lookup; exception disposition; and automated tests.

What it does not demonstrate: a complete DxP platform; 24x7 operations or high availability; SOAP modernization; API Gateway/OpenAPI deployment; HL7-to-FHIR conversion; FHIR R4 conformance; OMOP transformation; real-time event distribution; Solace; production partner provisioning; clinical decision support; DHA authorization or FedRAMP compliance.

See docs/DHA_EIDS_DxP_CROSSWALK.md, docs/DEMO_EVIDENCE.md, and docs/INTEGRATION_SEAM_COMPARISON.md.

## Four-focus-area summary
| AOI focus area | Repository fit |
|---|---|
| 1. High-Availability Operations and Security | Not demonstrated as an operational capability. |
| 2. Cloud-Native and API-Driven Modernization | Partial conceptual alignment; no deployed API, SOAP adapter, or container platform. |
| 3. Standards-Based, Real-Time Interoperability | Not demonstrated; sample contract is FHIR-style JSON, not FHIR R4 validation or HL7/OMOP exchange. |
| 4. Intelligent Automation and Partner Enablement | Strongest prototype fit: retrieval, LangGraph orchestration, deterministic partner validation, exception handling, citations, and human approval. |

## Local-only runtime
- LLM and embeddings use Ollama on the Windows workstation. `OLLAMA_BASE_URL` must be a loopback host (`localhost`, `127.0.0.1`, or `::1`) unless `LABS_ALLOW_REMOTE_OLLAMA=1` explicitly opts in to a remote Ollama server.
- Vector retrieval uses local Chroma. Collections are keyed by chunking config, embeddings model, and a fingerprint of the retrievable chart files, so a document edit is not reused just because the chunk count stayed the same. Force a rebuild with `build_vectorstore(..., rebuild=True)` or by deleting `.chroma/`.
- LangGraph workflows execute in the local Python process.
- Partner validation and local policy retrieval are deterministic Python; no LLM call is made in the validation or review path. Policy retrieval uses a LangChain `BaseRetriever` over fictional Markdown documents, ranks passages lexically, and returns source/section citations.
- No Solace, message broker, hosted model API, hosted embeddings, or cloud runtime is required.
- Graph construction uses the committed local system prompt in `data/prompt.md`. A configured `LANGSMITH_API_KEY` does not contact Prompt Hub. Set `LABS_ALLOW_PROMPT_HUB=1` only when you deliberately want remote prompt management.
- LangSmith tracing is disabled by default. Optional notebook features that explicitly enable LangSmith may transmit selected trace/evaluation data; they are not required for this local demo.

## Windows 11 quick start
Prerequisites: Windows 11 x64, Python 3.11, uv, and Ollama for Windows.
Install uv and Ollama, then from CMD in the repository directory:
    setup_windows.bat

Start Ollama, then verify:
    .venv\Scripts\python.exe scripts\check_setup.py

Run existing clinical-policy/chart Q&A:
    run_local.bat

Default local models:
    ollama pull qwen3.5:9b
    ollama pull qwen3-embedding:0.6b

The model factory accepts only ollama: specifications. `OLLAMA_BASE_URL` is restricted to loopback hosts unless `LABS_ALLOW_REMOTE_OLLAMA=1` opts in to a remote Ollama server. Hosted providers remain rejected. `check_setup.py`, `run_local.bat`, and `windows_smoke.bat` pin `ollama:qwen3.5:9b` / `ollama:qwen3-embedding:0.6b` for the process if `.env` still has a leftover hosted spec; they do not rewrite `.env`.

## Windows 11 live smoke
GitHub Actions runs on Ubuntu with Python 3.11. That suite is the fast deterministic check. It does not start Ollama or Chroma, and a green CI run does not verify Windows 11 installation, live model invocation, Chroma persistence, model-generated answers and citations, or LangGraph Studio.

After `setup_windows.bat` and with Ollama running, from CMD in the repository directory:
    windows_smoke.bat

The script pins local `ollama:` model specs for the process (it does not rewrite `.env` and it does not call hosted providers), runs `scripts/check_setup.py` (Python 3.11, Ollama tags, a live chat invoke, embeddings), indexes and reuses the local Chroma collection, retrieves NH-1042 passages, runs one live `rag_answer` with citations plus one `chart_qa_workflow` invoke, and compiles the four graphs in `langgraph.json`. It does not start the Studio server. LangSmith tracing stays off.

To exercise LangGraph Studio on this workstation:
    uv run langgraph dev
Open the printed URL (typically http://127.0.0.1:2024) and select `chart_qa_workflow`.

A passing smoke is evidence only for that machine, those models, and that run. It is not a substitute for the Ubuntu CI suite and is not production readiness.

## Partner onboarding demonstration
1. Load a synthetic partner submission from a local JSON fixture.
2. Deterministically validate required fields, selected field types, supported demo resource types, subject reference, date format, and coded values.
3. Retrieve relevant passages from the local fictional Markdown policy corpus, with source filenames, section headings, excerpts, and stable citation IDs.
4. Pause at a LangGraph human interrupt and display findings plus retrieved policy passages.
5. Persist the pending graph state to a local SQLite checkpointer. Exit the process, then resume the same thread from a new process with the reviewer decision.
6. Finalize the outcome. A reviewer cannot approve a payload that failed validation; it is returned for correction.

Start and persist a review (the process exits while paused):
    .venv\Scripts\python.exe scripts\run_partner_onboarding.py --mode start --payload examples\partner_payload_invalid.json

Copy the printed THREAD_ID, then resume from a separate process:
    .venv\Scripts\python.exe scripts\run_partner_onboarding.py --mode resume --thread-id <THREAD_ID> --decision approve --reviewer demo-reviewer --comment reviewed-after-restart

The default checkpoint database is .local\partner_onboarding_checkpoints.sqlite3. Use the valid fixture for the valid-submission scenario.

Run tests:
    .venv\Scripts\python.exe -m unittest discover -s tests -v

The same gate CI uses, after installing the `dev` extras:
    .venv\Scripts\python.exe -m ruff format --check .
    .venv\Scripts\python.exe -m ruff check .
    .venv\Scripts\python.exe -m mypy chart_qa_graph.py data evals partner_onboarding scripts tests utils

Expected outcomes:
- Valid payload + approve: APPROVED_FOR_DEMO_ONBOARDING
- Invalid payload + approve: RETURNED_FOR_CORRECTION
- Valid payload + reject: REJECTED_BY_REVIEWER

The tests cover deterministic partner validation, retrieved policy passages and source citations, approval/rejection, the non-bypassable validation rule, and recovery after reopening the SQLite checkpointer, plus chart-Q&A patient-context enforcement, entry masking on exposed graphs, vector-index fingerprinting after source edits, safety-event approve/reject with a stubbed workflow, and a Studio smoke that compiles all four `langgraph.json` graphs with a stub model. A live Studio test loads the real Ollama and deep-agent exports when those packages are installed and Ollama is reachable; it is skipped in CI. No test result is claimed until the suite is executed. The GitHub Actions workflow installs the slim deterministic dependencies, checks `ruff format` and `ruff check` on the Python sources, runs `mypy` on the application modules, and runs `python -m unittest discover -s tests -v`; it does not start Ollama or Chroma. Workshop notebooks stay outside that Ruff/mypy gate. Windows 11 installation, live Ollama answers, Chroma persistence, and Studio UI are covered by `windows_smoke.bat` on a workstation, not by CI.

## Architecture
    Windows 11 workstation
      Local Python process
        Existing clinical-policy assistant
          LangChain retrieval / tools
          Local Chroma
          Ollama chat + embedding models
          LangGraph chart workflow and human review
        New partner onboarding workflow
          Synthetic JSON submission
          Deterministic contract validator (no LLM)
          LangChain BaseRetriever + Markdown policy corpus + citations
          LangGraph interrupt / SQLite checkpoint / human approval
          Local outcome record

## Technical responsibility boundaries
- LangChain connects LLMs with retrieval, tools, APIs, structured outputs, and data sources.
- LangGraph coordinates stateful workflow nodes, routing, checkpoints, interrupts, and human approval.
- Deterministic services perform validation and authoritative data transformations; generative AI is not placed in the clinical transaction critical path.
- FHIR / HL7 / OMOP interoperability services, API Gateway / OpenAPI, and event distribution are separate platform capabilities and are not supplied here.
- Solace is intentionally excluded; no event transport or broker capability is claimed.

## Safety and limitations
- Fictional records, identifiers, partner submissions, and policies only.
- DEMO-* policy sources are illustrative local rules, not DHA directives or Government-approved policy.
- The validator checks a small documented example contract. It is not a complete FHIR validator, FHIR R4 profile conformance test, HL7 converter, terminology service, or OMOP transformation.
- Human approval is a demonstration control, not a DHA operational authorization process.
- `file_safety_event` appends to an in-memory list that is lost when the process exits. The LangGraph approval step does not make that log durable. There is no incident-management integration, operational reporting feed, or enterprise audit trail. For production, integrate with an authenticated, durable incident-management or clinical safety-reporting system, with audit history and appropriate access controls.
- Identifier masking (`utils/phi.py`) is demonstration-level regex and roster matching of names, MRN-like numbers, dates of birth, phones, and emails. A shared `mask_phi` entry runs first on every graph exposed in `langgraph.json` (`chart_qa_rag`, `chart_qa_agent`, `chart_qa_workflow`, `chart_qa_deep_agent`). The same policy masks retrieved chart passages and structured-record bodies before the model or a trace sees them; citation prefixes (`doc_id`, `NH-####`, FHIR resource ids) are kept separate so masking does not break citations. Graph entry rejects image and other non-text inputs because text masking cannot inspect pixels and this demo has no image-deidentification pipeline. Lower-level message masking still replaces any remaining non-text block with `[NON-TEXT]`. It is not HIPAA-compliant de-identification and not a production privacy control; unrecognized or unusually formatted identifiers can pass through.
- Patient binding is a model-override safeguard, not authentication or authorization. It stops a tool argument from switching charts after a session patient ID is set. Graph `patient_id` is a local-demo stand-in (`LABS_TRUST_GRAPH_PATIENT_INPUT`, default on). A multi-user deployment must set `LABS_TRUST_GRAPH_PATIENT_INPUT=0` and inject `patient_id` from authenticated server-side identity and chart authorization into invoke `context`. Client-supplied `configurable` values are not identity.
- This is not a production clinical system, complete DxP solution, or evidence of DHA/FedRAMP authorization.

## Existing workshop labs
| Lab | Capability |
|---|---|
| 00_setup_check | Local environment and model checks |
| 01_build_rag | Patient-filtered retrieval, grounding, and citations |
| 02_agent | LangChain agent, chart-note search, and structured lookup |
| 03_langgraph | Masking, intent routing, refusal, interrupt/resume, and human review |
| 04_evaluate | Answer and behavior evaluation |

Completed notebooks remain in workshop_walkthrough/ and take_home_lab/. Optional LangSmith exercises are not required by the local runner.
