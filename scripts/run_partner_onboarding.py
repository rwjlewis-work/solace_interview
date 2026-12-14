"""Two-command local demo: persist a review interrupt, restart, then resume."""

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")


def main():
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.types import Command
    from partner_onboarding.workflow import build_onboarding_graph

    parser = argparse.ArgumentParser(
        description="Local synthetic partner onboarding with durable human review"
    )
    parser.add_argument("--mode", choices=("start", "resume"), default="start")
    parser.add_argument(
        "--payload", default=str(ROOT / "examples" / "partner_payload_valid.json")
    )
    parser.add_argument("--thread-id", help="Required for resume; printed by start")
    parser.add_argument("--decision", choices=("approve", "reject"))
    parser.add_argument("--reviewer", default="demo-reviewer")
    parser.add_argument("--comment", default="")
    parser.add_argument(
        "--db", default=str(ROOT / ".local" / "partner_onboarding_checkpoints.sqlite3")
    )
    args = parser.parse_args()

    db_path = Path(args.db).resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "resume" and not args.thread_id:
        parser.error("--thread-id is required when --mode resume")

    config = {"configurable": {"thread_id": args.thread_id or str(uuid.uuid4())}}
    with SqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        graph = build_onboarding_graph(checkpointer=checkpointer)
        if args.mode == "start":
            payload = json.loads(Path(args.payload).read_text(encoding="utf-8"))
            state = graph.invoke({"payload": payload}, config)
            if not state.get("__interrupt__"):
                raise RuntimeError("Expected the graph to pause for human review.")
            request = state["__interrupt__"][0].value
            print("WORKFLOW PAUSED — checkpoint persisted to SQLite.")
            print(f"THREAD_ID={config['configurable']['thread_id']}")
            print(f"CHECKPOINT_DB={db_path}")
            print("\n=== REVIEW PACKET ===")
            print(json.dumps(request, indent=2))
            print(
                "\nExit this process. Resume from a new process using the thread ID above."
            )
            return 0

        snapshot = graph.get_state(config)
        if not snapshot or not snapshot.next:
            raise RuntimeError(
                "No pending workflow was found for this thread ID. Check the ID and checkpoint database."
            )
        decision = args.decision or input("Decision [approve/reject]: ").strip().lower()
        if decision not in {"approve", "reject"}:
            parser.error("A valid --decision (approve or reject) is required.")
        comment = args.comment or input("Review comment: ").strip()
        state = graph.invoke(
            Command(
                resume={
                    "decision": decision,
                    "reviewer": args.reviewer,
                    "comment": comment,
                }
            ),
            config,
        )

    print("\n=== FINAL OUTCOME ===")
    print(
        json.dumps(
            {
                "validation": state["validation"],
                "policy_matches": state["policy_matches"],
                "review": state["review"],
                "outcome": state["outcome"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
