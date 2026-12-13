"""V1': where does the run-to-run jitter of the explicit FEM come from? T1, truth setting, 3 runs per variant, each with independent 1e-8 m input perturbations.
python v1p_run.py [variants...]   -> out/v1p.json.  Jitter = rms over frames (>= 1) of the per-frame standard deviation of the z force across the 3 runs."""
import os, sys, json, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "4")
from v_common import *
pidlog(os.getpid(), "v1p_run " + " ".join(sys.argv[1:])); AG = HOME + "/agent0"; t = json.load(open(AG + "/scenarios/secret/truth.json")); V = np.load(t["mesh_truth"])["V"]; M1 = dict(t["mat_truth"])
ref = np.load(A0 + "/out/v0_ref.npz"); Fref = ref["Fmean_T1"]; floor = float(np.sqrt((ref["Fstd_T1"] ** 2).mean())); nf = len(Fref); on = Fref > 0.3; segs = []; k = 0
while k < nf:
    if on[k]:
        j = k
        while j + 1 < nf and on[j + 1]:
            j += 1
        segs.append([max(k - 3, 0), min(j + 3, nf - 1)]); k = j + 1
    else:
        k += 1
VAR = dict(a=(M1, None), b=(M1, dict(prec="f64")), c=(M1, dict(ms="off", sub_cap=64)), d=(M1, dict(segments=segs)), e=(dict(M1, hh=1.0), None), sm=(M1, dict(module=A0 + "/v_s4var_sm.py")))
NAME = dict(a="baseline", b="double-precision constitutive evaluation", c="no selective mass scaling (adaptive smaller step)", d="each poke from rest", e="no hysteresis (H = 1)", sm="smooth hysteresis reset")
want = sys.argv[1:] or list(VAR); fn = A0 + "/out/v1p.json"; out = json.load(open(fn)) if os.path.exists(fn) else dict(floor_v0=floor, segments=segs, variants={}); cnt = Counter()
for v in want:
    mat, var = VAR[v]; jobs = []
    for sd in (100, 101, 102):
        s = t["setup"]["1"]; j = make_job(1, V, mat, s["R"], s["t"], f"{AG}/scenarios/secret/traj_T1.npz", zf=s["zf"]); j["pert"] = 1e-8; j["seed"] = sd
        if var:
            j["var"] = var
        jobs.append(j)
    n0 = cnt.n - cnt.cached; Z = run_forwards(jobs, f"v1p:{v}", cnt, max_par=int(os.environ.get("V1P_PAR", "2"))); F = np.stack([z["F"][:, 2] for z in Z]); sd_ = F[:, 1:].std(0, ddof=1); mu = F.mean(0)
    frames = np.zeros(nf, bool); frames[1:] = True
    if v == "d":                                                                                      # only the frames that were simulated
        frames[:] = False
        for a, b in segs:
            frames[a + 1:b + 1] = True
    d = dict(name=NAME[v], jitter=float(np.sqrt((F[:, frames].std(0, ddof=1) ** 2).mean())), jitter_contact=float(np.sqrt((F[:, on & frames].std(0, ddof=1) ** 2).mean())), jitter_max=float(F[:, frames].std(0, ddof=1).max()),
             rms_vs_ref=float(np.sqrt(((mu - Fref)[frames] ** 2).mean())), peak=float(mu.max()), failed=[int(z["failed"]) for z in Z], wall=[float(z["wall"]) for z in Z], jmin=[float(z["jmin"]) for z in Z],
             sub_needed_max=[float(z["sub_needed_max"]) for z in Z if "sub_needed_max" in z], new_forwards=cnt.n - cnt.cached - n0, frames=int(frames.sum()))
    out["variants"][v] = d; jdump(out, fn)
    print(f"{v:3s} {NAME[v]:48s} jitter {d['jitter']:.4f} N (contact {d['jitter_contact']:.4f}, max {d['jitter_max']:.3f}) | mean vs V0 reference rms {d['rms_vs_ref']:.3f} N | peak {d['peak']:.2f} | failed {d['failed']} | wall {np.round(d['wall']).tolist()} s | new forwards {d['new_forwards']}", flush=True)
a = out["variants"].get("a")
if a:
    for v in ("b", "c"):
        if v in out["variants"]:
            d = out["variants"][v]; d["adopt"] = bool(d["jitter"] <= a["jitter"] / 3.0 and d["rms_vs_ref"] <= 2.0 * floor); print("adopt", v, d["adopt"], f"(jitter ratio {d['jitter'] / a['jitter']:.2f}, rms vs ref {d['rms_vs_ref']:.3f} vs 2 floors {2 * floor:.3f})")
    jdump(out, fn)
print("V0 floor", floor, "new forwards", cnt.n - cnt.cached, "process seconds", round(cnt.gpu_s))
