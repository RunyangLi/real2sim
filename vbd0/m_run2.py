"""vbd0 M (revision): material recovery on the TRUE geometry with the explicit forward.
  python m_run2.py m1              one-dimensional profiles (single runs, same jobs as the earlier m_run.py m1 so its cached forwards are reused) -> out/m1.json
  python m_run2.py m2 SC TIER      LM fit with V2'-style Jacobians (central +-5 %, 2 runs per side), <= 150 forwards -> out/m2_{SC}_{TIER}.json
Observation and noise: scenarios/obs.npz, scenarios/public.json (f_setup.py)."""
import os, sys, json, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
from v_common import *
import fl
pidlog(os.getpid(), "m_run2 " + " ".join(sys.argv[1:])); AG = HOME + "/agent0"; t = json.load(open(AG + "/scenarios/secret/truth.json")); V = np.load(t["mesh_truth"])["V"]; MT = dict(t["mat_truth"])
NAMES = fl.NAMES; TRUE = dict(sig_eq=MT["hmu"] * (1 - MT["g1"]), ep=MT["ha"], H=MT["hh"], s=MT["hs"], g1=MT["g1"]); PUB = fl.PUB
SIGN = float(np.sqrt(PUB["sig_F"] ** 2 + PUB["floor_pooled"] ** 2)); floor = PUB["floor_pooled"]; rms = lambda r: float(np.sqrt((r ** 2).mean()))
mode = sys.argv[1]
if mode == "m1":
    OBS = {n: np.load(A0 + "/out/v0_ref.npz")[f"Fmean_T{n}"] for n in (1, 2)}; cnt = Counter()

    def mat_of(p):
        return dict(MT, hmu=p["sig_eq"] / (1.0 - p["g1"]), ha=p["ep"], hh=p["H"], hs=p["s"], g1=p["g1"], g2=0.0)
    fac = [0.6, 0.7333, 0.8, 0.8667, 1.0, 1.1333, 1.2, 1.2667, 1.4]; plist = [dict(TRUE)]; idx = {}
    for k in NAMES:
        for f in fac:
            if f != 1.0:
                p = dict(TRUE); p[k] = TRUE[k] * f; idx[(k, f)] = len(plist); plist.append(p)
    jobs = [make_job(n, V, mat_of(p), t["setup"][str(n)]["R"], t["setup"][str(n)]["t"], f"{AG}/scenarios/secret/traj_T{n}.npz", zf=t["setup"][str(n)]["zf"]) for p in plist for n in (1, 2)]
    Z = run_forwards(jobs, "m1", cnt, max_par=fl.PAR); Fs = []
    for i in range(len(plist)):
        d = {}
        for j, n in enumerate((1, 2)):
            z = Z[2 * i + j]; d[n] = z["F"][:, 2].astype(float) if int(z["failed"]) < 0 else None
        Fs.append(d)
    R_ = lambda F: rms(np.concatenate([(F[n] - OBS[n])[1:] for n in (1, 2)])) if all(F[n] is not None for n in (1, 2)) else float("nan")
    base = R_(Fs[0]); out = dict(floor=floor, noise_level=SIGN, truth=TRUE, factors=fac, base_rms=base, prof={}, ident={})
    for k in NAMES:
        out["prof"][k] = [base if f == 1.0 else R_(Fs[idx[(k, f)]]) for f in fac]; lo, hi = out["prof"][k][fac.index(0.8)], out["prof"][k][fac.index(1.2)]; out["ident"][k] = bool(min(lo, hi) >= 2.0 * SIGN)
        print(f"{k:7s} rms(N) at {fac}: " + " ".join(f"{v:.3f}" for v in out['prof'][k]) + f" | -20% {lo:.3f} +20% {hi:.3f} vs 2 sigma_n {2 * SIGN:.3f} -> identifiable {out['ident'][k]}", flush=True)
    out.update(forwards=cnt.n, cached=cnt.cached, gpu_s=cnt.gpu_s); jdump(out, A0 + "/out/m1.json"); print("noise level", SIGN, "floor", floor, "base", base, "forwards", cnt.n, "cached", cnt.cached, "gpu_s", round(cnt.gpu_s))
elif mode == "m2":
    sc, tier = sys.argv[2], sys.argv[3]; m1 = json.load(open(A0 + "/out/m1.json")); free = [k for k in NAMES if m1["ident"][k]]; obs, sig = fl.load_obs(tier)
    p0 = fl.p_of_init(PUB["mat_init"][sc]); pt = dict(V=V, p=dict(p0)); vars_ = [("m", k) for k in free]; logf = open(f"{A0}/run/m2_{sc}_{tier}.log", "a")
    say = lambda *a: (print(*a, flush=True), logf.write(" ".join(str(x) for x in a) + "\n"), logf.flush())
    f = fl.lm_fit(pt, vars_, obs, sig, f"m2:{sc}:{tier}", cap=int(os.environ.get("M2_CAP", "120")), log=say); p = f["pt"]["p"]; iv = fl.interval(f["pt"], vars_, f["cov"])
    err = {k: p[k] / TRUE[k] - 1.0 for k in NAMES}; inn = {k: bool(iv[k]["lo"] <= TRUE[k] <= iv[k]["hi"]) for k in free}; fr = f["base"]["rms"]
    judge = dict(sig_eq=bool(abs(err["sig_eq"]) <= 0.03), H=bool(abs(err["H"]) <= 0.05), rms=bool(fr <= 1.2 * floor)) if tier == "clean" else dict(in_interval=bool(all(inn.values())))
    res = dict(scenario=sc, tier=tier, start=p0, final=p, truth=TRUE, free=free, fixed=[k for k in NAMES if k not in free], rms_final=fr, rms_start=f["hist"][0]["rms"], floor=floor, noise_level=SIGN,
               forwards=f["forwards"], refit_jac=f["refit_jac"], hist=f["hist"], interval=iv, err_rel=err, in_interval=inn, judge=judge, corr=(f["cov"] / np.outer(f["se"], f["se"])).tolist(), counter=dict(n=fl.CNT.n, cached=fl.CNT.cached, gpu_s=fl.CNT.gpu_s))
    jdump(res, f"{A0}/out/m2_{sc}_{tier}.json")
    say("final", {k: round(p[k], 5) for k in NAMES}, "| rel err %", {k: round(100 * err[k], 2) for k in NAMES}, "| rms", round(fr, 4), "floor", round(floor, 4), "| forwards", f["forwards"], "| in", inn, "| judge", judge)
