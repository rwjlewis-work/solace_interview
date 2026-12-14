"""Interactive local runner for the LangGraph workflow; synthetic records only."""

from __future__ import annotations
import argparse
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from utils.setup import ensure_local_runtime, load_env, quiet_known_warnings

    quiet_known_warnings()
    pinned = load_env()
    ensure_local_runtime(tracing=False)
    from utils.models import embeddings_id, model_id
    from chart_qa_graph import build_workflow
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    parser = argparse.ArgumentParser(description="Local synthetic chart Q&A")
    parser.add_argument("--patient", default="NH-1042", help="Synthetic patient key")
    args = parser.parse_args()
    print("Northfield Health — local chart Q&A (fictional data)")
    print(f"Model: {model_id()} | Embeddings: {embeddings_id()}")
    if pinned:
        print(
            "Using local Ollama for this process; hosted .env model specs are ignored."
        )
    print(
        "No clinical decisions. Never enter real patient information. Type exit to quit.\n"
    )
    graph = build_workflow(checkpointer=InMemorySaver())
    while True:
        question = input(f"[{args.patient}] Ask about this chart: ").strip()
        if question.lower() in {"exit", "quit"}:
            return 0
        if not question:
            continue
        config = {
            "configurable": {"thread_id": str(uuid.uuid4()), "patient_id": args.patient}
        }
        try:
            state = graph.invoke(
                {"question": question, "patient_id": args.patient}, config
            )
            while state.get("__interrupt__"):
                request = state["__interrupt__"][0].value
                print("\nHUMAN REVIEW REQUIRED")
                print(
                    request.get(
                        "summary",
                        "Possible patient-safety event; inspect workflow details.",
                    )
                )
                choice = input("Approve local demo filing? [y/N]: ").strip().lower()
                decision = (
                    {"type": "approve"}
                    if choice in {"y", "yes"}
                    else {"type": "reject", "message": "Not approved"}
                )
                state = graph.invoke(Command(resume=decision), config)
            answer = state.get("answer", {})
            print(f"\nDisposition: {answer.get('disposition', 'unknown')}")
            print(answer.get("answer", "No answer returned."))
            for c in answer.get("citations", []):
                print(
                    f"  Source: {c.get('doc_id')}#{c.get('section')} — {c.get('quote')}"
                )
            print(f"\nWorkflow: {' -> '.join(state.get('path', []))}\n")
        except Exception as exc:
            print(f"Request failed: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
