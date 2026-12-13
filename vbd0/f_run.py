"""vbd0 F: fixed flow on one scenario. python f_run.py SC [control] -> out/f_{SC}[_control]/result.json, events.jsonl"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
from v_common import pidlog
import flow
pidlog(os.getpid(), "f_run " + " ".join(sys.argv[1:])); sc = sys.argv[1]; ctl = len(sys.argv) > 2 and sys.argv[2] == "control"
r = flow.fixed(sc, f"f_{sc}" + ("_control" if ctl else ""), control=ctl)
print("DONE", r["tag"], "final", {k: round(v, 5) for k, v in r["final"].items()}, "free", r["free"], "dirs", r["dirs_force"], "conflict", r["conflict"], "T3", r["t3"], "forwards", r["forwards"], "new", r["new_forwards"])
