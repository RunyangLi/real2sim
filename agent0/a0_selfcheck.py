"""agent0 P1.5 self-check (scenario A, L0). Reads scenarios/secret (test harness, not part of the identification). -> out/selfcheck.json
1. truth geometry + truth material: force rms <= sigma_F and near-poke surface rms <= 0.5 mm.  2. geometry tool: surface rms error <= 0.8 mm.
3. physics tool on the truth geometry from the scenario A start values: sigma_p error <= 2 %."""
import os, sys, json, numpy as np
from a0_common import *
os.makedirs(A0 + "/out", exist_ok=True)
import a0_obs as O, a0_phys as PH, a0_engine as E, a0_score as S
pidlog(os.getpid(), "a0_selfcheck"); out = {}; t = S.truth(); scn = O.load_scene("A", "L0"); pub = scn["pub"]; cnt = Counter()
poses = {int(n): (np.array(v["R"]), np.array(v["t"])) for n, v in t["setup"].items()}
ph = PH.Phys(scn, t["V"], poses, {k: v for k, v in t["mat_truth"].items()}, cnt, "selfcheck1"); b = ph.base()
out["c1"] = dict(b, sigma_F=pub["sigma_F"], pass_=bool(b["force_rms_N"] <= pub["sigma_F"] and b["surf_rms_mm"] <= 0.5)); print("c1", out["c1"], flush=True); jdump(out, A0 + "/out/selfcheck.json")
eng = E.Engine("A", "L0", tag="selfcheck_geo"); A = lambda a, **p: eng.act(a, p, "selfcheck"); A("set_level", level=1)
for g in ("G1", "G3", "G4", "G6", "G2", "G5"):
    A("include", obs=g)
r = A("fit_geometry"); lev1 = S.surface_error(eng.shape.nodes(), t["V"], t["tri"])
if r["ok"] and r["result"]["escalate"]:
    A("set_level", level=2); r = A("fit_geometry")
e = S.surface_error(eng.shape.nodes(), t["V"], t["tri"]); e0 = S.surface_error(scn["V_init"], t["V"], t["tri"])
out["c2"] = dict(surf_rms_mm=e[0], surf_max_mm=e[1], level1_rms_mm=lev1[0], init_rms_mm=e0[0], report=r["result"], admission=eng.adm["admitted"], admission_worst=eng.adm["worst"], pass_=bool(e[0] <= 0.8)); print("c2", {k: out["c2"][k] for k in ("surf_rms_mm", "level1_rms_mm", "init_rms_mm", "pass_")}, flush=True)
jdump(out, A0 + "/out/selfcheck.json")
ph = PH.Phys(scn, t["V"], poses, pub["mat_init"], cnt, "selfcheck3"); b0 = ph.base(); idt = ph.sensitivities(); ph.free = list(idt["can_free"]); f = ph.fit(40, print)
err = {p: ph.mat[p] / t["mat_truth"][p] - 1 for p in PH.CAND}; out["c3"] = dict(start=b0, ident=idt, fit=f, rel_err=err, init_rel_err={p: pub["mat_init"][p] / t["mat_truth"][p] - 1 for p in PH.CAND}, pass_=bool(abs(err["hmu"]) <= 0.02))
out["forwards"] = cnt.n + eng.cnt.n; out["gpu_s"] = cnt.gpu_s + eng.cnt.gpu_s; out["pass_"] = bool(out["c1"]["pass_"] and out["c2"]["pass_"] and out["c3"]["pass_"]); jdump(out, A0 + "/out/selfcheck.json"); print("c3", err, out["pass_"])
