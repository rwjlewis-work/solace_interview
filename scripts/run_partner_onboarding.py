"""Run synthetic partner onboarding locally with a human interrupt."""
import argparse,json,sys,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
def main():
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command
    from partner_onboarding.workflow import build_onboarding_graph
    p=argparse.ArgumentParser(); p.add_argument("payload",nargs="?",default=str(ROOT/"examples"/"partner_payload_valid.json")); a=p.parse_args()
    payload=json.loads(Path(a.payload).read_text(encoding="utf-8"))
    graph=build_onboarding_graph(InMemorySaver()); config={"configurable":{"thread_id":str(uuid.uuid4())}}
    state=graph.invoke({"payload":payload},config)
    while state.get("__interrupt__"):
        print("\n=== REVIEW REQUEST ==="); print(json.dumps(state["__interrupt__"][0].value,indent=2))
        choice=input("Decision [approve/reject]: ").strip().lower()
        if choice not in {"approve","reject"}: choice="reject"
        reviewer=input("Reviewer ID [demo-reviewer]: ").strip() or "demo-reviewer"
        comment=input("Review comment: ").strip()
        state=graph.invoke(Command(resume={"decision":choice,"reviewer":reviewer,"comment":comment}),config)
    print("\n=== FINAL OUTCOME ===")
    print(json.dumps({"validation":state["validation"],"policy_matches":state["policy_matches"],"review":state["review"],"outcome":state["outcome"]},indent=2))
if __name__=="__main__": main()
