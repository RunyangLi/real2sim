"""demo runs for the user (not dataset): foam-dice groups with 6 materials spread over E (log quantiles), current code.
usage: python t_demo.py GROUP_SUFFIX [GROUP_SUFFIX ...]   e.g. d0 d1 d2 d3 | v00 | v01 ; output ROOT/smoke/demo"""
import sys, json, time, numpy as np
import sim_group as SG
from common import ROOT, log_pid
log_pid("t_demo " + " ".join(sys.argv[1:]))
P = json.load(open(f"{ROOT}/plan.json"))
for suf in sys.argv[1:]:
    g = [x for x in P["groups"] if x["id"] == f"train/B_foam_dice/{suf}"][0]
    ms = sorted(g["materials"], key=lambda m: m["E"]); idx = sorted(set(np.round(np.linspace(0, len(ms) - 1, 6)).astype(int).tolist()))
    mats = [ms[i] for i in idx]; t0 = time.time()
    print(suf, "materials", [(m["slot"], round(m["E"] / 1e3, 1), round(m["nu"], 2)) for m in mats], flush=True)
    r = SG.run_group(g, mats, f"{ROOT}/smoke/demo", retry_seed=0)
    first = dict(r["failed"]); final = {}
    if first:
        r2 = SG.run_group(g, [m for m in mats if m["slot"] in first], f"{ROOT}/smoke/demo", retry_seed=1); final = dict(r2["failed"])
    print("RESULT", suf, "first", first, "final", final, f"{time.time() - t0:.0f}s", flush=True)
