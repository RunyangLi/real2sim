"""vbd0 F / A / M library: forces of an identification point (explicit FEM, replicate means), Levenberg-Marquardt material fits with V2'-style Jacobians,
geometry classification (steps 3-5), alignment release (step 6), T3 check and intervals (step 7). Used by m_run2.py, f_run.py and a_run.py.
Identification side: reads scenarios/public.json, scenarios/obs.npz, out/m1.json and the G outputs. Never reads scenarios/secret/ (only f_setup.py and f_score.py do).
T3 observations (scenarios/holdout/) are read only by t3_check(), whose result is never shown to the LLM.
A point = dict(V=nodes, p=material dict (sig_eq, ep, H, s, g1), rod=m, dzf=m, tau=s). Every forward gets a 1e-8 m input perturbation with its own seed:
base evaluations use seeds 3000+r, the plus side of a difference 1000+r, the minus side 2000+r (same seeds as V2', so forwards are shared through the content cache)."""
import os, json, time, numpy as np
from v_common import *
RF = run_forwards                                                           # replaced by a mock in local tests
NAMES = ("sig_eq", "ep", "H", "s", "g1"); R_REP = 2; STEP_M = 0.05; STEP_A = dict(rod=0.5e-3, dzf=0.5e-3, tau=3e-3); UNIT_A = dict(rod=1e3, dzf=1e3, tau=1e3)   # mm, mm, ms
STEP_G = 10.0; FPS = 30.0; PAR = int(os.environ.get("V_PAR", "2")); CNT = Counter()
PUBF = A0 + "/scenarios/public.json"; PUB = json.load(open(PUBF)) if os.path.exists(PUBF) else None
LO_A = dict(rod=-5e-3, dzf=-3e-3, tau=-30e-3); HI_A = dict(rod=5e-3, dzf=3e-3, tau=30e-3)


def load_obs(tier="noisy"):
    Z = np.load(A0 + "/scenarios/obs.npz"); obs = {n: Z[f"F{n}" + ("c" if tier == "clean" else "")] for n in (1, 2)}
    sig = {n: (PUB["sig"][str(n)] if tier == "noisy" else PUB["floor"][str(n)]) for n in (1, 2)}; return obs, sig


def mat_of(p):
    return dict(PUB["mat_const"], hmu=p["sig_eq"] / (1.0 - p["g1"]), ha=p["ep"], hh=p["H"], hs=p["s"], g1=p["g1"], g2=0.0)


def p_of_init(mi):
    return dict(sig_eq=mi["hmu"] * (1 - mi["g1"]), ep=mi["ha"], H=mi["hh"], s=mi["hs"], g1=mi["g1"])


def job(pt, n, seed):
    s = PUB["setup"][str(n)]; j = make_job(n, pt["V"], mat_of(pt["p"]), s["R"], s["t"], s["traj"], zf=s["zf"] + pt.get("dzf", 0.0), rod_shift=pt.get("rod", 0.0)); j["pert"] = 1e-8; j["seed"] = int(seed); return j


def runs(entries, takes, tag):
    """entries: list of (point, seeds). -> list (per entry) of dict take -> array (R, frames) of Fz. Raises RuntimeError if a forward failed."""
    jobs = [job(pt, n, sd) for pt, seeds in entries for sd in seeds for n in takes]; Z = RF(jobs, tag, CNT, max_par=PAR); out = []; i = 0
    for pt, seeds in entries:
        d = {n: [] for n in takes}
        for sd in seeds:
            for n in takes:
                z = Z[i]; i += 1
                if int(z["failed"]) >= 0:
                    raise RuntimeError(f"forward failed at frame {int(z['failed'])} (take {n}, seed {sd})")
                d[n].append(z["F"][:, 2].astype(float))
        out.append({n: np.array(v) for n, v in d.items()})
    return out


def shift(F, tau):
    """Simulated force seen with a time offset tau (s): F(t - tau), linear interpolation, held at the ends."""
    if tau == 0.0:
        return F
    t = np.arange(len(F)) / FPS; return np.interp(t - tau, t, F)


def resid(Fm, tau, obs, sig, takes=(1, 2)):
    return np.concatenate([(shift(Fm[n], tau) - obs[n])[1:] / sig[n] for n in takes])


def frms(Fm, tau, obs, takes=(1, 2)):
    """Unweighted force rms (N) over the takes (frames >= 1)."""
    d = np.concatenate([(shift(Fm[n], tau) - obs[n])[1:] for n in takes]); return float(np.sqrt((d ** 2).mean()))


def moved(pt, var, sgn, geo=None):
    q = dict(pt, p=dict(pt["p"]))
    if var[0] == "m":
        q["p"][var[1]] = pt["p"][var[1]] * (1.0 + sgn * STEP_M)
    elif var[0] == "a":
        q[var[1]] = pt.get(var[1], 0.0) + sgn * STEP_A[var[1]]
    elif var[0] == "g":
        q["V"] = pt["V"] + sgn * STEP_G * geo["modes"][var[1]]
    return q


def hstep(var):
    """Variable step of the central difference in the fit variables (log for material, mm / ms for alignment, standard deviations for geometry)."""
    return {"m": np.log((1 + STEP_M) / (1 - STEP_M)) / 2, "a": STEP_A[var[1]] * UNIT_A.get(var[1], 1.0) if var[0] == "a" else 0, "g": STEP_G}[var[0]]


def base(pt, obs, sig, tag, takes=(1, 2)):
    F = runs([(pt, [3000 + r for r in range(R_REP)])], takes, tag)[0]; Fm = {n: F[n].mean(0) for n in takes}
    r = resid(Fm, pt.get("tau", 0.0), obs, sig, takes); return dict(Fm=Fm, runs=F, r=r, cost=float(r @ r), rms=frms(Fm, pt.get("tau", 0.0), obs, takes))


def jac(pt, vars_, obs, sig, tag, b=None, geo=None, takes=(1, 2)):
    """Columns d r / d var by central differences of replicate means (R_REP per side). tau: from the base mean, no forwards.
    -> dict(J (frames x vars), se (per column norm of the per-frame standard error), snr, norm)."""
    b = b or base(pt, obs, sig, tag + ":base", takes); fw = [v for v in vars_ if not (v[0] == "a" and v[1] == "tau")]; ent = []
    for v in fw:
        ent += [(moved(pt, v, +1, geo), [1000 + r for r in range(R_REP)]), (moved(pt, v, -1, geo), [2000 + r for r in range(R_REP)])]
    F = runs(ent, takes, tag + ":jac") if ent else []; cols = []; ses = []; tau = pt.get("tau", 0.0)
    for v in vars_:
        h = hstep(v)
        if v[0] == "a" and v[1] == "tau":
            dt = STEP_A["tau"]; c = np.concatenate([(shift(b["Fm"][n], tau + dt) - shift(b["Fm"][n], tau - dt))[1:] / sig[n] for n in takes]) / (2 * h); cols.append(c); ses.append(0.0); continue
        i = fw.index(v); P, M = F[2 * i], F[2 * i + 1]
        c = (resid({n: P[n].mean(0) for n in takes}, tau, obs, sig, takes) - resid({n: M[n].mean(0) for n in takes}, tau, obs, sig, takes)) / (2 * h); cols.append(c)
        se = np.concatenate([np.sqrt((P[n].var(0, ddof=1) + M[n].var(0, ddof=1)) / R_REP)[1:] / sig[n] for n in takes]) / (2 * h); ses.append(float(np.linalg.norm(se)))
    J = np.stack(cols, 1); nrm = np.linalg.norm(J, axis=0); return dict(J=J, se=np.array(ses), norm=nrm, snr=np.where(np.array(ses) > 0, nrm / np.maximum(ses, 1e-30), np.inf), vars=list(vars_), base=b)


def getv(pt, v):
    return float(np.log(pt["p"][v[1]])) if v[0] == "m" else pt.get(v[1], 0.0) * UNIT_A[v[1]]


def setv(pt, v, x, p0):
    if v[0] == "m":
        lo = 0.4 * p0[v[1]]; hi = 2.5 * p0[v[1]]; hi = min(hi, 0.98) if v[1] == "H" else min(hi, 0.8) if v[1] == "g1" else hi; pt["p"][v[1]] = float(min(max(np.exp(x), lo), hi))
    else:
        pt[v[1]] = float(min(max(x / UNIT_A[v[1]], LO_A[v[1]]), HI_A[v[1]]))


def lm_fit(pt0, vars_, obs, sig, tag, cap=100, p_bounds=None, log=None):
    """Levenberg-Marquardt on the fit variables. Jacobian: jac() at the start, Broyden rank-one updates, one recomputation after 3 accepted steps if the cap allows.
    cap counts requested forwards (cached ones included). Steps limited to x1.5 (material) and 1 mm / 10 ms (alignment).
    Stops: largest relative step < 1 %, cost decrease < 1 %, damping > 1e3, or the cap. Covariance (JtJ)^-1 of the scaled residual at the end (last Jacobian)."""
    pb = p_bounds or dict(pt0["p"]); n0 = CNT.n; pt = dict(pt0, p=dict(pt0["p"])); hist = []; say = log or (lambda *a: None)
    if not vars_:
        b = base(pt, obs, sig, tag + ":base"); return dict(pt=pt, base=b, J=np.zeros((len(b["r"]), 0)), cov=np.zeros((0, 0)), vars=[], hist=[dict(rms=b["rms"], cost=b["cost"], what="start")], forwards=CNT.n - n0, refit_jac=0)
    jj = jac(pt, vars_, obs, sig, tag); b = jj["base"]; J = jj["J"]; lam = 1e-2; nacc = 0; nre = 0
    hist.append(dict(fw=CNT.n - n0, x={v[1]: getv(pt, v) for v in vars_}, rms=b["rms"], cost=b["cost"], what="start")); say(f"start rms {b['rms']:.4f} cost {b['cost']:.1f} vars {[v[1] for v in vars_]}")
    while CNT.n - n0 + 2 * R_REP <= cap:
        A = J.T @ J; g = J.T @ b["r"]; d = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g); q = dict(pt, p=dict(pt["p"]))
        for i, v in enumerate(vars_):
            lim = np.log(1.5) if v[0] == "m" else (10.0 if v[1] == "tau" else 1.0); setv(q, v, getv(pt, v) + float(np.clip(d[i], -lim, lim)), pb)
        dl = np.array([getv(q, v) - getv(pt, v) for v in vars_])
        try:
            bq = base(q, obs, sig, tag + ":trial"); ok = bq["cost"] < b["cost"]
        except RuntimeError as e:
            bq = None; ok = False; say("trial failed:", str(e)[:80])
        hist.append(dict(fw=CNT.n - n0, x={v[1]: getv(q, v) for v in vars_}, rms=bq["rms"] if bq else None, cost=bq["cost"] if bq else None, what="accepted" if ok else "rejected", lam=lam))
        say(f"fw {CNT.n - n0} trial rms {bq['rms'] if bq else float('nan'):.4f} (current {b['rms']:.4f}) lam {lam:.1e} {'accepted' if ok else 'rejected'} step {np.round(dl, 3).tolist()}")
        if ok:
            small = np.abs(dl).max() < 0.01 or (b["cost"] - bq["cost"]) < 0.01 * b["cost"]; J = J + np.outer(bq["r"] - b["r"] - J @ dl, dl) / max(dl @ dl, 1e-30); pt, b = q, bq; lam = max(lam / 3.0, 1e-4); nacc += 1
            if small:
                break
            if nacc % 3 == 0 and nre == 0 and CNT.n - n0 + 2 * R_REP * len([v for v in vars_ if v != ("a", "tau")]) + 2 * R_REP <= cap:
                jj = jac(pt, vars_, obs, sig, tag, b=b); J = jj["J"]; nre += 1
        else:
            lam *= 4.0
            if lam > 1e3:
                break
    cov = np.linalg.pinv(J.T @ J); return dict(pt=pt, base=b, J=J, cov=cov, se=np.sqrt(np.maximum(np.diag(cov), 0)), vars=list(vars_), hist=hist, forwards=CNT.n - n0, refit_jac=nre)


# ---------------------------------------------------------------- geometry (steps 3-5)
def load_geo(sc, variant="default"):
    d = f"{A0}/out/g_{sc}_{variant}"; c = np.load(d + "/shape_cov.npz"); r = json.load(open(d + "/result.json"))
    return dict(V=np.load(d + "/shape.npy"), modes=c["modes"].astype(float), sig=np.ones(len(c["modes"])), level=int(r["adopted"]), variant=variant, dir=d, mode_rms_mm=r["mode_rms_mm"])


def classify(pt, mvars, geo, obs, sig, tag, Jm=None):
    """J_g along the 6 principal directions (+-STEP_G standard deviations, R_REP per side) and J_m (material + released alignment) at the point;
    reduced information H_red = Jg' (I - P_m) Jg, rho_k = H_red[k,k] sigma_k^2, material-mimic share, classes; SNR < 2 -> 'unusable' (counted as force-undetermined)."""
    gv = [("g", k) for k in range(len(geo["modes"]))]; jg = jac(pt, gv, obs, sig, tag + ":Jg", geo=geo); b = jg["base"]
    jm = Jm if Jm is not None else (jac(pt, mvars, obs, sig, tag + ":Jm", b=b) if mvars else None); Jg = jg["J"]; Jmm = jm["J"] if jm is not None else np.zeros((len(b["r"]), 0))
    Q = np.eye(len(b["r"])) - (Jmm @ np.linalg.pinv(Jmm) if Jmm.shape[1] else 0.0); QJ = Q @ Jg; H = Jg.T @ QJ; g = QJ.T @ b["r"]; rows = []
    for k in range(Jg.shape[1]):
        rho = float(H[k, k] * geo["sig"][k] ** 2); mim = float(1.0 - (QJ[:, k] @ QJ[:, k]) / max(Jg[:, k] @ Jg[:, k], 1e-30)); snr = float(jg["snr"][k])
        cls = "unusable" if snr < 2 else "determined" if rho >= 1 else "partial" if rho >= 0.1 else "undetermined"; dk = float(-g[k] / H[k, k]) if H[k, k] > 1e-9 else 0.0
        rows.append(dict(k=k, rho=rho, mimic=mim, snr=snr, cls=cls, delta_sd=dk, mode_rms_mm=geo["mode_rms_mm"][k]))
    return dict(rows=rows, H=H, g=g, Jg=Jg, Jm=Jmm, base=b, mvars=list(mvars), Q=None)


def consistency(cl, dirs):
    from scipy.stats import chi2
    if not dirs:
        return dict(dirs=[], chi2=0.0, thr=0.0, consistent=True, delta=[], delta_comb=[])
    S = list(dirs); H = cl["H"][np.ix_(S, S)]; g = cl["g"][S]; d = -np.linalg.solve(H, g); c2 = float(d @ d); thr = float(chi2.ppf(0.95, len(S)))   # Sigma_g = I in standard-deviation units
    dc = -np.linalg.solve(H + np.eye(len(S)), g); return dict(dirs=S, chi2=c2, thr=thr, consistent=bool(c2 <= thr), delta=d.tolist(), delta_comb=dc.tolist())


def apply_geo(V, geo, dirs, dc):
    V = V.copy()
    for k, x in zip(dirs, dc):
        V = V + x * geo["modes"][k]
    return V


def inflate(cov, cl, undet):
    """Material covariance plus the part carried by the force-undetermined geometry directions (one standard deviation each)."""
    if not undet or cl["Jm"].shape[1] == 0:
        return cov
    Jm = cl["Jm"]; A = -np.linalg.pinv(Jm.T @ Jm) @ Jm.T @ cl["Jg"][:, undet]; n = cov.shape[0]; add = A @ A.T; return cov + add[:n, :n]


def t3_check(pt, tag):
    """Held-out T3: replicate-mean force of the final point vs the T3 observation. Result is reported, never fed back."""
    Z = np.load(A0 + "/scenarios/holdout/obs_T3.npz"); obs = {3: Z["F3"]}; s3 = float(Z["sig3"]); F = runs([(pt, [3000 + r for r in range(R_REP)])], (3,), tag + ":T3")[0]
    Fm = {3: F[3].mean(0)}; r = frms(Fm, pt.get("tau", 0.0), obs, (3,)); return dict(rms=r, noise_level=s3, ratio=r / s3)


def interval(pt, vars_, cov):
    se = np.sqrt(np.maximum(np.diag(cov), 0)); out = {}
    for i, v in enumerate(vars_):
        x = getv(pt, v)
        if v[0] == "m":
            out[v[1]] = dict(value=pt["p"][v[1]], lo=float(np.exp(x - 2 * se[i])), hi=float(np.exp(x + 2 * se[i])), se_rel=float(se[i]))
        else:
            out[v[1]] = dict(value=x, lo=x - 2 * se[i], hi=x + 2 * se[i], se=float(se[i]), unit="mm" if v[1] != "tau" else "ms")
    return out
