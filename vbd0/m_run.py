"""vbd0 M: material recovery on the truth geometry with the EXPLICIT forward (user decision 12-10: implicit route dropped) and large-step finite differences.
  python m_run.py m1                     one-dimensional profiles -> out/m1.json
  python m_run.py m2 SC TIER [SEED]      fit from the material start of scenario SC (A or C); TIER clean | noisy -> out/m2_{SC}_{TIER}.json
Observation: z force of T1 and T2 (frames >= 1); truth = mean of the 8 explicit reference runs of V0 (out/v0_ref.npz). One evaluation = one parameter set on T1 and T2."""
import os, sys, json, time, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
from v_common import *
pidlog(os.getpid(), "m_run " + " ".join(sys.argv[1:])); AG = HOME + "/agent0"; t = json.load(open(AG + "/scenarios/secret/truth.json")); V = np.load(t["mesh_truth"])["V"]; MT = dict(t["mat_truth"])
ref = np.load(A0 + "/out/v0_ref.npz"); v0 = json.load(open(A0 + "/out/v0.json")); OBS = {n: ref[f"Fmean_T{n}"] for n in (1, 2)}; SIGF = 0.122
FLOOR = {n: float(np.sqrt((ref[f"Fstd_T{n}"] ** 2).mean())) for n in (1, 2)}; NF = {n: len(OBS[n]) - 1 for n in (1, 2)}
floor = float(np.sqrt(sum(FLOOR[n] ** 2 * NF[n] for n in (1, 2)) / sum(NF.values()))); SIGN = float(np.sqrt(SIGF ** 2 + floor ** 2))          # pooled noise floor and noise level
NAMES = ("sig_eq", "ep", "H", "s", "g1"); TRUE = dict(sig_eq=MT["hmu"] * (1 - MT["g1"]), ep=MT["ha"], H=MT["hh"], s=MT["hs"], g1=MT["g1"]); cnt = Counter()


def mat_of(p):
    return dict(MT, hmu=p["sig_eq"] / (1.0 - p["g1"]), ha=p["ep"], hh=p["H"], hs=p["s"], g1=p["g1"], g2=0.0)


def evaluate(plist, tag):
    """Forces of each parameter set on T1 and T2 -> list of dict take -> Fz."""
    jobs = [make_job(n, V, mat_of(p), t["setup"][str(n)]["R"], t["setup"][str(n)]["t"], f"{AG}/scenarios/secret/traj_T{n}.npz", zf=t["setup"][str(n)]["zf"]) for p in plist for n in (1, 2)]
    Z = run_forwards(jobs, tag, cnt, max_par=4); out = []
    for i in range(len(plist)):
        d = {}
        for j, n in enumerate((1, 2)):
            z = Z[2 * i + j]
            if int(z["failed"]) >= 0:
                raise RuntimeError(f"forward failed at frame {int(z['failed'])} for {plist[i]}")
            d[n] = z["F"][:, 2].astype(float)
        out.append(d)
    return out


def resid(F, obs):
    return np.concatenate([(F[n] - obs[n])[1:] for n in (1, 2)])


rms = lambda r: float(np.sqrt((r ** 2).mean()))
mode = sys.argv[1]
if mode == "m1":
    fac = [0.6, 0.7333, 0.8, 0.8667, 1.0, 1.1333, 1.2, 1.2667, 1.4]; plist = [dict(TRUE)]; idx = {}
    for k in NAMES:
        for f in fac:
            if f != 1.0:
                p = dict(TRUE); p[k] = TRUE[k] * f; idx[(k, f)] = len(plist); plist.append(p)
    Fs = evaluate(plist, "m1"); base = rms(resid(Fs[0], OBS)); out = dict(floor=floor, floor_take=FLOOR, sig_F=SIGF, noise_level=SIGN, truth=TRUE, factors=fac, base_rms=base, prof={}, per_take={}, ident={}, step={})
    for k in NAMES:
        out["prof"][k] = [base if f == 1.0 else rms(resid(Fs[idx[(k, f)]], OBS)) for f in fac]
        out["per_take"][k] = {n: [rms((Fs[0 if f == 1.0 else idx[(k, f)]][n] - OBS[n])[1:]) for f in fac] for n in (1, 2)}
        lo, hi = out["prof"][k][fac.index(0.8)], out["prof"][k][fac.index(1.2)]; out["ident"][k] = bool(min(lo, hi) >= 2.0 * SIGN)
        st = None                                                                                     # FD step for M2: smallest of 13.3 %, 20 %, 26.7 %, 40 % whose force rms (plus side) reaches 5 floors
        for f in (1.1333, 1.2, 1.2667, 1.4):
            if out["prof"][k][fac.index(f)] >= 5.0 * floor:
                st = f - 1.0; break
        out["step"][k] = st
        print(f"{k:7s} rms(N) at factors {fac}: " + " ".join(f"{v:.3f}" for v in out['prof'][k]) + f" | +-20%: {lo:.3f} {hi:.3f} vs 2 sigma_n {2 * SIGN:.3f} -> identifiable {out['ident'][k]} | FD step {st}", flush=True)
    out["forwards"] = cnt.n; out["cached"] = cnt.cached; out["gpu_s"] = cnt.gpu_s; jdump(out, A0 + "/out/m1.json"); print("floor", floor, "noise level", SIGN, "base rms", base, "forwards", cnt.n, "cached", cnt.cached, "gpu_s", round(cnt.gpu_s))
elif mode == "m2":
    sc, tier = sys.argv[2], sys.argv[3]; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1; m1 = json.load(open(A0 + "/out/m1.json")); mi = t["mat_init"][sc]
    p0 = dict(sig_eq=mi["hmu"] * (1 - mi["g1"]), ep=mi["ha"], H=mi["hh"], s=mi["hs"], g1=mi["g1"]); free = [k for k in NAMES if m1["ident"][k] and m1["step"][k]]; fixed = [k for k in NAMES if k not in free]
    rng = np.random.default_rng(seed); obs = {n: OBS[n] + (SIGF * rng.normal(size=OBS[n].shape) if tier == "noisy" else 0.0) for n in (1, 2)}; sig = SIGN if tier == "noisy" else floor
    lo = {k: 0.4 * p0[k] for k in NAMES}; hi = dict({k: 2.5 * p0[k] for k in NAMES}, H=0.98, g1=0.8); CAP = 30; nev = [0]; log = []
    clip = lambda p: {k: float(min(max(p[k], lo[k]), hi[k])) for k in NAMES}

    def ev(plist, what):
        nev[0] += len(plist); return [resid(F, obs) for F in evaluate(plist, f"m2:{sc}:{tier}:{what}")]

    def jac(p, r):
        """Forward differences in log parameters, step = the M1 step of each parameter (towards the side that stays inside the bounds)."""
        pl = []; hs = []
        for k in free:
            f = 1.0 + m1["step"][k]; f = f if p[k] * f <= hi[k] else 1.0 / f; q = dict(p); q[k] = p[k] * f; pl.append(q); hs.append(np.log(f))
        R = ev(pl, "jac"); return np.stack([(R[i] - r) / hs[i] for i in range(len(free))], 1)

    p = clip(p0); r = ev([p], "start")[0]; lam = 1e-2; J = jac(p, r); nacc = 0; log.append(dict(ev=nev[0], p=dict(p), rms=rms(r), what="start")); print("start", p, "rms", rms(r), "free", free, "fixed", fixed, flush=True)
    while nev[0] < CAP:
        A = J.T @ J; g = J.T @ r; d = np.linalg.solve(A + lam * np.diag(np.diag(A)), -g); d = np.clip(d, -np.log(1.5), np.log(1.5)); q = dict(p)
        for i, k in enumerate(free):
            q[k] = p[k] * float(np.exp(d[i]))
        q = clip(q); dl = np.array([np.log(q[k] / p[k]) for k in free]); rq = ev([q], "trial")[0]; ok = (rq @ rq) < (r @ r)
        log.append(dict(ev=nev[0], p=dict(q), rms=rms(rq), what="accepted" if ok else "rejected", lam=lam)); print(f"ev {nev[0]} trial rms {rms(rq):.4f} (current {rms(r):.4f}) lam {lam:.1e} {'accepted' if ok else 'rejected'} step% {np.round(100 * (np.exp(dl) - 1), 1).tolist()}", flush=True)
        if ok:
            small = np.abs(dl).max() < 0.01 or (r @ r - rq @ rq) < 0.01 * (r @ r)
            J = J + np.outer(rq - r - J @ dl, dl) / max(dl @ dl, 1e-30); p, r = q, rq; lam = max(lam / 3.0, 1e-4); nacc += 1                      # Broyden update
            if small:
                break
            if nacc % 2 == 0 and nev[0] + len(free) + 1 <= CAP:
                J = jac(p, r)
        else:
            lam *= 4.0
            if lam > 1e3:
                break
    nopt = nev[0]; J = jac(p, r); cov = sig ** 2 * np.linalg.inv(J.T @ J); se = np.sqrt(np.diag(cov))                                              # interval: +-2 s.e. in log parameters
    res = dict(scenario=sc, tier=tier, seed=seed, start=p0, final=p, truth=TRUE, free=free, fixed=fixed, rms_final=rms(r), rms_start=log[0]["rms"], floor=floor, noise_level=SIGN, sigma_used=sig, evals_opt=nopt, evals_total=nev[0],
               forwards=cnt.n, cached=cnt.cached, gpu_s=cnt.gpu_s, log=log, se_log=dict(zip(free, se.tolist())), corr=(cov / np.outer(se, se)).tolist(),
               err_rel={k: p[k] / TRUE[k] - 1.0 for k in NAMES}, interval={k: [p[k] * float(np.exp(-2 * s_)), p[k] * float(np.exp(2 * s_))] for k, s_ in zip(free, se)})
    res["in_interval"] = {k: bool(res["interval"][k][0] <= TRUE[k] <= res["interval"][k][1]) for k in free}
    res["judge"] = dict(sig_eq=bool(abs(res["err_rel"]["sig_eq"]) <= 0.03), H=bool(abs(res["err_rel"]["H"]) <= 0.05), rms=bool(res["rms_final"] <= 1.2 * floor)) if tier == "clean" else dict(in_interval=bool(all(res["in_interval"].values())))
    jdump(res, f"{A0}/out/m2_{sc}_{tier}.json")
    print("final", {k: round(p[k], 5) for k in NAMES}, "| rel err %", {k: round(100 * res["err_rel"][k], 2) for k in NAMES}, "| rms", round(res["rms_final"], 4), "floor", round(floor, 4), "| evals", nopt, "+", nev[0] - nopt,
          "| interval", {k: [round(a, 5) for a in v] for k, v in res["interval"].items()}, "in", res["in_interval"], "| judge", res["judge"])
