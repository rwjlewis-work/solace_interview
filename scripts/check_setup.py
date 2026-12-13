#!/usr/bin/env python
"""Verify local Python, Ollama, models, inference, embeddings and Chroma."""
from __future__ import annotations
import json,os,sys,traceback,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); RESULTS=[]
def check(name,fn,warn=False):
    try:
        detail=fn() or ""; RESULTS.append((name,"PASS")); print(f"[PASS] {name:24s} {detail}")
    except Exception as exc:
        status="WARN" if warn else "FAIL"; RESULTS.append((name,status))
        print(f"[{status}] {name:24s} {type(exc).__name__}: {str(exc).splitlines()[0][:140]}")
        if os.getenv("CHECK_SETUP_DEBUG"): traceback.print_exc()
def main():
    print("Local chart Q&A setup check\n")
    def py():
        v=sys.version_info
        if (v.major,v.minor)!=(3,11): raise RuntimeError(f"Python {v.major}.{v.minor}; project requires 3.11")
        return f"{v.major}.{v.minor}.{v.micro}"
    check("Python 3.11",py)
    def env():
        from utils.setup import load_env
        pinned=load_env()
        loc=".env loaded" if (ROOT/".env").exists() else ".env absent; defaults active"
        if pinned:
            return loc+"; process-local ollama: pin for "+", ".join(pinned)+" (hosted .env specs are not used)"
        return loc
    check("Environment",env)
    from utils.models import embeddings_id,get_embeddings,get_model,model_id
    def ollama():
        url=os.getenv("OLLAMA_BASE_URL","http://localhost:11434").rstrip("/")+"/api/tags"
        with urllib.request.urlopen(url,timeout=5) as response: names=[m["name"] for m in json.load(response).get("models",[])]
        specs=(model_id(),embeddings_id())
        missing=[s.split(":",1)[1] for s in specs if not any(n==s.split(":",1)[1] or n.startswith(s.split(":",1)[1]+":") for n in names)]
        if missing: raise RuntimeError("Missing model(s): "+", ".join(missing))
        return "Ollama reachable; configured models present"
    check("Ollama + models",ollama)
    check("Local chat inference",lambda:str(get_model().invoke("Reply READY").content)[:60])
    check("Local embeddings",lambda:f"dimension {len(get_embeddings().embed_query('chart record'))}")
    def chroma():
        import chromadb
        from langchain_chroma import Chroma
        return "Chroma available; persistent index in .chroma/"
    check("Local vector store",chroma,True)
    failures=[x for x in RESULTS if x[1]=="FAIL"]
    print(f"\n{len(RESULTS)-len(failures)}/{len(RESULTS)} checks passed.")
    return 1 if failures else 0
if __name__=="__main__": raise SystemExit(main())
