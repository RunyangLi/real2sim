"""test the per-material contact stiffness on the two failure cases seen on the foam dice:
(a) 0.25 m drop (group d0): the 8 soft materials that inverted + 2 stiffer ones; (b) vertical poke (v00): stiff / median / soft.
usage: python t_ke.py drop|poke"""
import sys, json, time
import sim_group as SG
from common import ROOT, log_pid
case = sys.argv[1]; log_pid(f"t_ke {case}")
P = json.load(open(f"{ROOT}/plan.json"))
if case == "drop":
    g = [x for x in P["groups"] if x["id"] == "train/B_foam_dice/d0"][0]
    mats = [m for m in g["materials"] if m["slot"] in (25, 5, 30, 22, 29, 18, 26, 8, 0, 14)]
else:
    g = [x for x in P["groups"] if x["id"] == "train/B_foam_dice/v00"][0]
    mats = [dict(E=E, nu=nu, rho=37.6, k_damp=E * 1e-3, mu_table=0.5, mu_tool=0.3, slot=i, split="train", perturbed_from=-1)
            for i, (E, nu) in enumerate(((420e3, 0.42), (30e3, 0.3), (2e3, 0.2)))]
t0 = time.time()
res = SG.run_group(g, mats, f"{ROOT}/smoke/ke_test_{case}", retry_seed=0)
print("RESULT", case, "failed", res["failed"], "segments", len(res["segments"]), f"{time.time() - t0:.0f}s", flush=True)
