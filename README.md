# Northfield Health chart Q&A — local LangChain / LangGraph demo

> **Synthetic-data notice:** every patient, note, medication, dose, policy and the Northfield Health system are fictional teaching data. This is not a clinical tool. Never enter real patient information.

A local chart assistant built with LangChain, LangGraph, Chroma and Ollama. It answers factual questions about one synthetic patient record with document/section citations. It refuses treatment recommendations, flags possible safety events for human review, and masks identifiers before model invocation.

## Local-only runtime

- LLM and embeddings run through Ollama on the Windows workstation.
- Vector database is persistent local Chroma (.chroma/).
- LangGraph executes in the local Python process; the interactive runner uses an in-memory checkpointer.
- The terminal runner and existing Jupyter notebooks / local LangGraph Studio provide the interfaces.
- No Solace, message broker, cloud model API, hosted embeddings, or cloud runtime is required.
- LangSmith tracing and hosted experiment dashboards are disabled by default. Optional LangSmith notebook features require explicit configuration and transmit selected trace/evaluation data to that service; they are not required for the local demo.

## Windows 11 quick start

Prerequisites: Windows 11 x64, Python 3.11, uv, and Ollama for Windows.

Install uv: https://docs.astral.sh/uv/getting-started/installation/
Install Ollama: https://ollama.com/download

From CMD in the repository directory:

    setup_windows.bat

This creates .env from .env.example, installs the pinned dependencies, and downloads the default local models. Start the Ollama application first if it is not already running.

Verify:

    .venv\Scripts\python.exe scripts\check_setup.py

Run the interactive LangGraph workflow:

    run_local.bat

Select another synthetic patient:

    run_local.bat --patient NH-1017

Type exit to quit. A possible safety event pauses the workflow and requires an explicit human approval before the local demo filing step.

## Local models

Defaults in .env.example:

    OLLAMA_BASE_URL=http://localhost:11434
    LABS_MODEL=ollama:qwen3.5:9b
    LABS_EMBEDDINGS=ollama:qwen3-embedding:0.6b
    LABS_JUDGE_MODEL=ollama:qwen3.5:9b
    LANGSMITH_TRACING=false

Pull manually if needed:

    ollama pull qwen3.5:9b
    ollama pull qwen3-embedding:0.6b

Model names may be changed to other locally installed Ollama models. The model factory accepts only ollama: specifications and rejects hosted providers.

## Optional local LangGraph Studio

From CMD:

    .venv\Scripts\langgraph.exe dev --host 127.0.0.1 --port 2024

Connect to http://127.0.0.1:2024. The server binds to loopback and is not exposed to the network.

## Learning path

| Lab | Capability |
|---|---|
| 00_setup_check | Local environment and model checks |
| 01_build_rag | Patient-filtered retrieval, grounding and citations |
| 02_agent | LangChain agent, chart-note search and structured record lookup |
| 03_langgraph | PHI masking, intent routing, refusal, interrupt/resume and human review |
| 04_evaluate | Answer and behavior evaluation |

Completed workshop notebooks are in workshop_walkthrough/; take-home notebooks are in take_home_lab/. Notebook evaluation features that call LangSmith are optional and are not required by the local runner.

## Architecture

    Windows 11
      Local Python process
        LangGraph workflow
          PHI masking and intent routing
          LangChain agent
            Local Chroma retrieval
            Synthetic FHIR-style JSON lookup
          Human-review interrupt
        Ollama chat model (localhost)
        Ollama embedding model (localhost)
        Local synthetic Markdown / JSON corpus

## Safety and scope

- Fictional records only; no real PHI or clinical guidance.
- Answers are grounded in retrieved chart passages and cite source document and section.
- Treatment decisions are declined; emergencies are directed to the appropriate clinical response process.
- Potential safety events require human approval before the demo filing step.
- PHI masking is a teaching safeguard, not a guarantee of de-identification.
- This is not a production clinical system, certified interoperability deployment, or DHA/FedRAMP compliance claim.

## Troubleshooting

| Symptom | Resolution |
|---|---|
| Ollama connection refused | Start Ollama; verify http://localhost:11434/api/tags |
| Model not found | Run the two ollama pull commands above |
| Chroma issue | Run uv sync; retrieval has an in-memory fallback |
| Stale retrieval results | Stop the app and delete local .chroma/ to rebuild |
| Python version mismatch | Run setup from the repo root; uv manages the Python 3.11 constraint |
| LangSmith auth error | Local execution does not require LangSmith; leave tracing false and its key unset |
