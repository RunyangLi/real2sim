"""test: rod penetration on the foam dice (contact point of group train/B_foam_dice/v00 or h0), one poke, 3 materials.
usage: python t_pen.py CONTACT_R KIND(poke_v|poke_h)"""
import sys, json, time, numpy as np
import sim_group as SG
from common import ROOT, log_pid
r = float(sys.argv[1]); kind = sys.argv[2] if len(sys.argv) > 2 else "poke_v"
log_pid(f"t_pen r={r} {kind}")
SG.SIM["contact_r"] = r
iid = "v00" if kind == "poke_v" else "h0"
grp = dict(split="train", shape="B_foam_dice", shape_kind="cube", interaction=iid, kind=kind, id=f"train/B_foam_dice/{iid}")
mats = []
for i, (E, nu) in enumerate(((420e3, 0.42), (30e3, 0.3), (2e3, 0.2))):
    mats.append(dict(E=E, nu=nu, rho=37.6, k_damp=E * 1e-3, mu_table=0.5, mu_tool=0.3, slot=i, split="train", perturbed_from=-1))
t0 = time.time()
res = SG.run_group(grp, mats, f"{ROOT}/smoke/pen_r{r}_{kind}", retry_seed=0)
print("RESULT r", r, kind, "failed", res["failed"], "segments", len(res["segments"]), f"{time.time() - t0:.0f}s", flush=True)
