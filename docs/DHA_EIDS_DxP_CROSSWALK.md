# DHA EIDS / DxP mission and capability crosswalk

## Mission context
The EIDS DxP AOI #02 solution concept describes a mission-essential healthcare data-exchange environment supporting the Military Health System Information Platform and real-time clinical and operational exchanges with more than 15 external systems and partners. The Government seeks to sustain legacy Data Exchange Services (DES) and Access Control Services Data Access Layer (ACS-DAL) while modernizing toward scalable, cloud-native, API-driven, standards-based services that support near-real-time exchange and future AI/ML use cases.

This repository is a local, synthetic-data demonstration of selected intelligent-application and partner data-quality workflow patterns. It is not the DxP platform and does not implement the complete AOI solution.

## Four-focus-area traceability
| AOI focus area | Government objective | Repository demonstration | Status / evidence gap |
|---|---|---|---|
| 1. High-Availability Operations and Security | 24x7 DES / ACS-DAL sustainment, proactive monitoring, Tier 2/3 response, IAVM, Zero Trust, continuous ATO readiness | Local execution, synthetic-data safeguards, explicit human review, durable local checkpoint | Not demonstrated operationally: no HA, 24x7 staffing, SOC/SIEM, incident response, IAVM, RMF/ATO evidence, enterprise identity, or production security boundary. |
| 2. Cloud-Native and API-Driven Modernization | SOAP coexistence, containerized microservices, API Gateway, API-first design and OpenAPI lifecycle | Local Python workflow modules and documented example JSON contract | Partial conceptual alignment only: no SOAP adapter, API Gateway, OpenAPI endpoint, container deployment, CI/CD, migration/rollback, or approved cloud runtime. |
| 3. Standards-Based, Real-Time Interoperability | HL7-to-FHIR conversion, FHIR R4 mappings, OMOP CDM transformations, real-time event streaming / EDA | Deterministic checks against a small FHIR-style demonstration contract | Not standards conformance: no HL7 converter, official FHIR R4 profile validation, terminology service, OMOP ETL, real-time exchange, event broker, or Solace. |
| 4. Intelligent Automation and Partner Enablement | Automated ML data preparation, low-latency clinical inference use cases, developer portal, automated partner onboarding and sandboxes | LangChain/LangGraph clinical-policy patterns plus synthetic partner validation, retrieval from local policy documents, exception handling, durable interrupt/resume human approval | Strongest prototype alignment. No production developer portal, partner identity provisioning, API catalog, sandbox provisioning, enterprise inference service, or automated ML data-preparation pipeline. |

## Technical responsibility boundaries
- LangChain connects an LLM with retrieval, tools, APIs, structured outputs, and data sources. It is not an event broker or complete integration platform.
- LangGraph provides stateful workflow orchestration, routing, checkpoints, interrupts, and human approval. The onboarding graph coordinates deterministic validation, local policy retrieval, reviewer decision, and final disposition.
- The local policy retriever implements LangChain's `BaseRetriever` / `Document` interface over a small deterministic lexical ranker and local Markdown sections. It returns source filenames, section anchors, passages, and stable citation IDs. It is not semantic/vector retrieval and does not call an LLM.
- The SQLite checkpointer persists graph state across process restarts for this lightweight local demo. It is not a distributed or HA persistence tier.
- Deterministic validation performs the demo contract checks. The LLM is not asked to validate or repair payloads, perform authoritative mappings, or accept transactions.
- FHIR / HL7 / OMOP services remain separate deterministic interoperability capabilities. FHIR-style JSON is not proof of FHIR R4 conformance.
- API Gateway / OpenAPI remain separate synchronous API exposure, contract lifecycle, and access-policy capabilities. An example JSON file is not a deployed partner API.
- Event distribution / Solace is intentionally excluded. No broker, publish/subscribe, event distribution, or asynchronous integration is claimed.

## Partner onboarding workflow
1. Load a synthetic partner submission from a local JSON fixture.
2. Run deterministic checks for required fields, selected types, supported demo resource types, subject reference, date format, and coded values.
3. Retrieve relevant passages from the local fictional Markdown policy corpus and include source, section, excerpt, and citation ID.
4. LangGraph interrupts for human review and presents validation findings plus retrieved policy passages.
5. The reviewer explicitly approves or rejects. Approval cannot override failed validation: invalid payloads are returned for correction.
6. Persist the pending graph state in SQLite; resume the same thread from a new process and record a local outcome.
7. No data is transmitted to DHA, no event is published, and no clinical use is authorized.

## Demonstration evidence
Run tests:
    .venv\Scripts\python.exe -m unittest discover -s tests -v

Start a workflow:
    .venv\Scripts\python.exe scripts\run_partner_onboarding.py --mode start --payload examples\partner_payload_invalid.json

Resume after the first process exits:
    .venv\Scripts\python.exe scripts\run_partner_onboarding.py --mode resume --thread-id <THREAD_ID> --decision approve

See docs/DEMO_EVIDENCE.md for the test inventory, two-process demonstration, and the Windows 11 live smoke (`windows_smoke.bat`), and docs/INTEGRATION_SEAM_COMPARISON.md for the architecture comparison. GitHub Actions does not start Ollama or Chroma.

## Boundaries and dependencies
- All partner and patient identifiers and payloads are synthetic.
- Chart-workflow identifier masking (`utils/phi.py`) is demonstration-level regex and roster matching. It is not HIPAA-compliant de-identification and not a production privacy control.
- Patient binding is a tool-level safeguard against model-supplied chart IDs. It is not authentication, access control, or evidence that the operator is authorized to open a chart. Multi-user use requires server-side identity and authorization to populate the session patient ID.
- `file_safety_event` is an in-memory demo log. Events disappear when the process exits. Human approval does not create durable incident history or an enterprise audit trail. Production use requires an authenticated incident-management or clinical safety-reporting system with audit history and access controls.
- Policy documents in policy_docs/ are fictional demonstration material, not DHA directives or Government-approved policy.
- The validator is a narrow example contract, not a full FHIR validator or substitute for partner ICDs, API specifications, FHIR profiles, terminology rules, or Government-approved mappings.
- The source solution concept identifies the Draft SOO (Attachment 1), architecture/interface inventory, ICDs/API specifications/FHIR profiles, operational SLAs, hosting/authorization boundary, clinical AI intended-use controls, and broker deployment decisions as dependencies for a complete solution design.
- Local Windows/Ollama execution does not demonstrate production availability, security authorization, FedRAMP compliance, or deployment suitability.
- Recommendations and demonstration acceptance criteria in the source concept are proposals, not Government statements.
