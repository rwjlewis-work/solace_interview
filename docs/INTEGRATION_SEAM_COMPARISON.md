# Integration-seam comparison: LangChain + LangGraph versus a separately assembled workflow

## Purpose and scope
This is a qualitative comparison for the repository's small synthetic partner-onboarding use case. It is an architecture inventory, not a controlled benchmark, total-cost study, or measured lines-of-code comparison. A conventional implementation can also be cohesive if it uses a platform that already bundles these capabilities.

## Component and interface inventory

| Concern | LangChain + LangGraph implementation in this demo | Conventional separately integrated implementation |
|---|---|---|
| Policy corpus and retrieval | Local Markdown corpus plus an application-owned lexical ranker exposed through LangChain's `BaseRetriever` and `Document` interfaces | Select a search/vector service, define its ingestion format and metadata schema, write query client and result adapter |
| Workflow orchestration | LangGraph StateGraph nodes, edges, state, and interrupt/resume | Select workflow engine or implement a state machine; write adapters between workflow state and retrieval/validation services |
| Human approval | LangGraph interrupt pauses the graph; Command resumes the same thread | Select approval UI/task queue, create request/response API, correlate task IDs to workflow instances, and handle callbacks |
| Durable state | LangGraph SQLite checkpointer stores pending state and resumes after process restart | Select database/state store, define persistence schema, serialize workflow context, and implement resume/recovery logic |
| Deterministic validation | Application-owned Python validator | Application-owned Python validator |
| Final disposition and audit fields | Application-owned Python node records reviewer, decision, findings count, and policy citation IDs | Application-owned workflow/service logic records the same business outcome |
| Runtime and model access | Local Python process; Ollama for model-enabled parts of the broader demo; no model call in this validator/review path | Depends on selected platform; potentially separate model, retrieval, workflow, and approval services |

## Concrete interfaces in this repository

| Boundary | Interface used | Ownership |
|---|---|---|
| Policy retrieval → workflow | `LocalPolicyRetriever.invoke(query) -> list[Document]`; metadata carries `citation`, `source`, `title`, `section`, and lexical `score` | LangChain supplies the retriever and document contracts; this application supplies corpus loading and ranking. |
| Workflow construction → persistence | `build_onboarding_graph(checkpointer=SqliteSaver)` | LangGraph supplies graph compilation and checkpointer protocol; the application chooses SQLite and the database path. |
| Pause → reviewer | `interrupt(review_packet)` | LangGraph supplies the interrupt mechanism; the application defines the review packet and reviewer fields. |
| Reviewer → workflow resume | `graph.invoke(Command(resume={decision, reviewer, comment}), config)` with the original `thread_id` | LangGraph supplies resume semantics; the CLI gathers and validates the decision. |
| Submission → validation | `validate_payload(payload) -> {valid, findings, validator}` | Entirely application-specific deterministic Python. |
| Review → disposition | `finalize_node(state)` | Entirely application-specific business rules; an approval cannot override failed validation. |

There is no HTTP service-to-service interface, message broker, external approval callback, or hosted state service in this local demonstration. The primary integration boundaries are Python calls and the LangGraph state/checkpointer contract.

## Where LangChain and LangGraph reduce seams

- **Shared Python application model:** the policy search implements LangChain's retriever/document contract, and the retrieved documents flow directly into LangGraph state rather than through a separate retrieval service API.
- **Workflow-native human pause:** the graph interrupt and resume mechanism avoids building a separate callback protocol for this demo.
- **Checkpoint integration:** a LangGraph checkpointer persists graph state without application code designing a bespoke workflow-state schema.
- **One state contract:** validation results, retrieved LangChain `Document` passages (serialized into citation dictionaries), review decisions, and final outcomes travel through one graph state.

These are real framework capabilities used by the sample. They reduce the number of separately integrated framework products in this architecture; they do not eliminate application integration.

## Application-specific code that remains

| Code / interface | Why it remains application-owned |
|---|---|
| `partner_onboarding/workflow.py` validation rules | The partner contract and exception semantics are domain-specific. |
| `policy_docs/*.md` and retrieval ranking | The policy corpus, chunk/section conventions, relevance terms, and citations must be supplied and governed by the application. The current retriever is lexical and intentionally small; it is not vector/semantic search. |
| Graph state and node wiring | LangGraph supplies the orchestration runtime, but the developer defines state fields, node functions, edges, and the approval payload. |
| Reviewer identity, decision, and comment | The demo records these fields; a real system still needs enterprise identity, authorization, reviewer assignment, and audit policy. |
| Outcome mapping | The business meaning of approve/reject/return-for-correction is application-specific. |
| Local CLI and SQLite file lifecycle | The demo CLI, database path, backup, retention, access controls, and operational procedures are application concerns. |

## Side-by-side seam assessment

| Assessment dimension | LangChain + LangGraph | Separately integrated components |
|---|---|---|
| Number of framework products | Fewer in this prototype: LangGraph provides orchestration, interrupt/resume, and checkpointer integration; LangChain supplies reusable LLM/retrieval abstractions in the broader application | Usually more independently selected products unless a unified platform bundles them |
| Cross-product API contracts | Mostly Python function/state boundaries within one process | Often includes service APIs, callback contracts, task IDs, credentials, and network failure handling |
| Human approval integration | Native graph interrupt/resume used | Typically a workflow-to-task/approval adapter plus callback/resume adapter |
| Persistence integration | Checkpointer interface with SQLite implementation | Workflow engine state store or custom persistence layer and recovery integration |
| Domain-specific business logic | Still required | Still required |
| Operational responsibilities | Still required; local SQLite is not HA or multi-user scale | Still required; may be supplied by managed products but adds configuration and governance |

## Conclusion for the DHA EIDS / DxP discussion

A supportable claim is:

> LangGraph with LangChain offers a cohesive Python architecture for retrieval-informed, human-gated workflows. LangGraph supplies workflow state, orchestration, interrupt/resume, and checkpoint integration; LangChain provides reusable model, retrieval, and tool abstractions. This can reduce the number of independently integrated framework components and cross-product interfaces compared with assembling separate retrieval, workflow, and approval products. Application-specific validation, policy content, reviewer identity and authorization, outcome rules, and operational controls remain necessary.

Avoid claiming "the fewest integration seams" or "the least custom code" as an established fact. This repository does not include a second implementation, a measured seam count, or a LOC comparison. To substantiate a comparative claim, build the same acceptance tests in a defined alternative stack and measure integration interfaces, custom glue LOC, failure/recovery behavior, and operational dependencies.

## Evidence pointers
- `partner_onboarding/workflow.py`: state, deterministic validation, policy retrieval node, interrupt, and final disposition.
- `scripts/run_partner_onboarding.py`: start/pause and resume CLI using the persistent SQLite checkpointer.
- `tests/test_partner_onboarding.py`: policy retrieval/citation, approval/rejection, validation guardrail, and checkpointer reopen test.
- `policy_docs/`: fictional source documents retrieved by the onboarding flow.
- `docs/DEMO_EVIDENCE.md`: test and process-restart instructions.
