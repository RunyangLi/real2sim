"""vbd0 G3: shape estimate of one agent0 scenario with the cage levels and the noise-adjusted criteria. python g_run.py SC default|far [NULLREPS]
No forward simulation, no truth. Reads agent0/scenarios/{SC}/public.json and the L1 observations; writes vbd0/out/g_{SC}_{variant}/."""
import os, sys, json, time, copy, numpy as np
from v_common import *
import g_obs as O, g_geom as G
LAMS = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0); NOUT = 12; ZSUP = 0.00003


def build(scn, far):
    pub = scn["pub"]; fit, held = [], []
    for n in pub["takes_fit"]:
        tk = scn["takes"][n]; sp = pub["start_pose"][str(n)]; R0, t0 = np.array(sp["R"]), np.array(sp["t"]); idx = [k for k in range(tk["nf"]) if tk["free"][k]]
        for j, k in enumerate(idx):
            (held if j % 3 == 2 else fit).append(dict(P=tk["pts"][k], R=R0.copy(), t=t0.copy(), take=n, k=k, kind="G1", tip=tk["tips"][k], ax=tk["axes"][k]))
        if far:
            for k in [k for k in range(tk["nf"]) if not tk["free"][k]][::2]:
                P = tk["pts"][k]; fit.append(dict(P=P[np.linalg.norm(P - tk["tips"][k], axis=1) > 0.080], R=R0.copy(), t=t0.copy(), take=n, k=k, kind="G2", tip=tk["tips"][k], ax=tk["axes"][k]))
    return fit, held


def evalframes(shape, frames, zf):
    """Pose-only fit of every frame on the fixed shape -> mean squared distance (m^2), all residuals."""
    surf = G.Surf(shape.nodes(), shape.tri); ds = []
    for f in frames:
        f["R"], f["t"], d = G.fit_pose(surf, f["P"], f["R"], f["t"], SIG_S, zf, ZSUP, iters=8); ds.append(d)
    d = np.concatenate(ds); return float((d ** 2).mean()), d


def fit(shape, frames, zf, lam=None):
    if lam is not None:
        shape.lam = lam
    return G.fit_geometry(shape, frames, SIG_S, zf, use_support=True, n_outer=NOUT)


def cv(shape0, level, fitf, zf):
    """Frame-block cross-validation of the regularisation strength at this level, starting from the state of shape0 (the level below). -> table, chosen strength."""
    order = sorted(range(len(fitf)), key=lambda i: (fitf[i]["take"], fitf[i]["k"])); fold = np.zeros(len(fitf), int)
    for pos, i in enumerate(order):
        fold[i] = (pos // 5) % 5
    tab = []
    for lam in LAMS:
        ms = []
        for q in range(5):
            sh = copy.deepcopy(shape0); sh.set_level(level); tr = [copy.deepcopy(fitf[i]) for i in range(len(fitf)) if fold[i] != q]; te = [copy.deepcopy(fitf[i]) for i in range(len(fitf)) if fold[i] == q and fitf[i]["kind"] == "G1"]
            fit(sh, tr, zf, lam); ms.append(evalframes(sh, te, zf)[0])
        tab.append(dict(lam=lam, mean=float(np.mean(ms)), se=float(np.std(ms, ddof=1) / np.sqrt(5)), folds=ms))
    b = min(tab, key=lambda r: r["mean"]); ok = [r for r in tab if r["lam"] >= b["lam"] and r["mean"] <= b["mean"] + b["se"]]; return tab, max(r["lam"] for r in ok), b["lam"]


def sample(X, tri, tip, ax, rng, zf, n=3000):
    """Same sampling as agent0/a0_scen.sample: area weighted, minus the support face (< 2 mm above the table) and the neighbourhood of the stick."""
    A = 0.5 * np.linalg.norm(np.cross(X[tri[:, 1]] - X[tri[:, 0]], X[tri[:, 2]] - X[tri[:, 0]]), axis=1); up = ax if ax[2] > 0 else -ax; out = []; m_ = 0
    while m_ < n:
        i = rng.choice(len(tri), 6000, p=A / A.sum()); u = rng.random((6000, 2)); m = u.sum(1) > 1; u[m] = 1 - u[m]
        p = X[tri[i, 0]] + u[:, 0:1] * (X[tri[i, 1]] - X[tri[i, 0]]) + u[:, 1:2] * (X[tri[i, 2]] - X[tri[i, 0]]); a = (p - tip) @ up; perp = np.linalg.norm(p - tip - a[:, None] * up, axis=1)
        p = p[(p[:, 2] > zf + 0.002) & ~((perp < 0.015) & (a > -0.015))]; out.append(p); m_ += len(p)
    return np.concatenate(out)[:n]


def null_test(shape_a, level_b, lam_b, fitf, heldf, zf, nrep, seed):
    """Improvement of the held-out mean square from level a to level b on clouds that contain only noise around the level-a shape (same frames, poses, sampling, sigma_s)."""
    rng = np.random.default_rng(seed); V = shape_a.nodes(); out = []
    for r in range(nrep):
        def synth(f):
            X = V @ f["R"].T + f["t"]; P = sample(X, shape_a.tri, f["tip"], f["ax"], rng, zf) + rng.normal(0, SIG_S, (3000, 3))
            if f["kind"] == "G2":
                P = P[np.linalg.norm(P - f["tip"], axis=1) > 0.080]
            return dict(f, P=P, R=f["R"].copy(), t=f["t"].copy())
        sf = [synth(f) for f in fitf]; sh_ = [synth(f) for f in heldf]; sh = copy.deepcopy(shape_a); fit(sh, sf, zf); ma = evalframes(sh, copy.deepcopy(sh_), zf)[0]
        sh.set_level(level_b); fit(sh, sf, zf, lam_b); mb = evalframes(sh, copy.deepcopy(sh_), zf)[0]; out.append(ma - mb)
    return out


def boot(shape, nrep=20, block=5, seed=1):
    """Frame-block bootstrap at the final linearisation (as agent0) -> node std, covariance of the shape parameters, principal directions."""
    L = shape._lin; rng = np.random.default_rng(seed); nf = len(L["blocks"]); nb = int(np.ceil(nf / block)); Gs = []
    for r in range(nrep):
        pick = rng.integers(0, nb, nb); wf = np.bincount(np.concatenate([np.arange(p * block, min((p + 1) * block, nf)) for p in pick]), minlength=nf).astype(float); Gs.append(G._schur_solve(L["blocks"], L["Hreg"], L["breg"], wf)[0])
    Gs = np.array(Gs); Gs -= Gs.mean(0); g0 = shape.get(); V = shape.nodes(); D = []
    for dg in Gs:
        shape.set(g0 + dg); D.append(shape.nodes() - V)
    shape.set(g0); D = np.array(D); std = np.sqrt((D ** 2).sum(-1).mean(0) * nrep / (nrep - 1)); cov = Gs.T @ Gs / (nrep - 1); w, U = np.linalg.eigh(cov); o = np.argsort(-w)[:6]; modes = []
    for k in o:
        shape.set(g0 + np.sqrt(max(w[k], 0)) * U[:, k]); modes.append(shape.nodes() - V)
    shape.set(g0); return dict(node_std=std, cov=cov, eigval=w[o], eigvec=U[:, o].T, modes=np.array(modes))


def report(shape, fitf, heldf, lab, parea, zf):
    hf = copy.deepcopy(heldf); ps = G.patch_stats(shape, hf, lab, parea, SIG_S, zf, True); ms = ps["rms"] ** 2; cnt = ps["count"]; obs = ps["observed"]; thr = 2 * SIG_S / np.sqrt(np.maximum(cnt, 1)); okp = obs & (np.abs(ps["mean"]) <= thr)
    free = [f for f in fitf if f["kind"] == "G1"]; gap = max(abs(float((shape.nodes() @ f["R"].T + f["t"])[:, 2].min() - zf)) for f in free); gdef = [float((shape.nodes() @ f["R"].T + f["t"])[:, 2].min() - zf) for f in fitf if f["kind"] == "G2"]
    return dict(level=shape.level, lam=shape.lam, heldout_ms=ms, heldout_rms_mm=1e3 * ps["rms"], heldout_mean_mm=1e3 * ps["mean_all"], patch_ok_area=float(parea[okp].sum() / parea[obs].sum()), patches_observed=int(obs.sum()),
                patch_table=[dict(patch=int(i), n=int(cnt[i]), mean_mm=1e3 * float(ps["mean"][i]), thr_mm=1e3 * float(thr[i]), ok=bool(okp[i]), area_cm2=1e4 * float(parea[i])) for i in np.where(obs)[0]],
                support_gap_mm=1e3 * gap, deformed_gap_mm=dict(median=float(np.median(gdef)) * 1e3, min=float(np.min(gdef)) * 1e3) if gdef else None, inverted=shape.inverted(), scales=np.exp(shape.ls).tolist(),
                density=MASS / float(G.tetvol(shape.nodes(), shape.T).sum()), observed=obs)


if __name__ == "__main__":
    sc, variant = sys.argv[1], sys.argv[2]; nrep = int(sys.argv[3]) if len(sys.argv) > 3 else 20; tag = f"g_{sc}_{variant}"; out = f"{A0}/out/{tag}"; os.makedirs(out, exist_ok=True); pidlog(os.getpid(), f"g_run {sc} {variant}"); t0 = time.time()
    scn = O.load_scene(sc, "L1"); pub = scn["pub"]; zf = pub["z_floor"]; fitf, heldf = build(scn, variant == "far"); shape = G.Shape(scn["V_init"], scn["T"], scn["tri"], 1); lab, parea = G.make_patches(scn["V_init"], scn["tri"], 100)
    res = dict(tag=tag, scenario=sc, variant=variant, frames_fit=len(fitf), frames_heldout=len(heldf), frames_far=sum(f["kind"] == "G2" for f in fitf), levels={}, tests={}); log = lambda *a: print(f"[{tag} {time.time() - t0:.0f}s]", *a, flush=True)
    fit(shape, fitf, zf); st = {1: (copy.deepcopy(shape), copy.deepcopy(fitf))}; rep = report(shape, fitf, heldf, lab, parea, zf); res["levels"][1] = {k: v for k, v in rep.items() if k != "observed"}; log("level 1", rep["heldout_rms_mm"], rep["patch_ok_area"], rep["scales"])
    adopted = 1
    for lev in (2, 3):
        sa, fa = st[lev - 1]; tab, lam, lam_min = cv(sa, lev, fa, zf); sh = copy.deepcopy(sa); sh.set_level(lev); fb = copy.deepcopy(fa); fit(sh, fb, zf, lam); rep = report(sh, fb, heldf, lab, parea, zf); st[lev] = (sh, fb)
        res["levels"][lev] = dict({k: v for k, v in rep.items() if k != "observed"}, cv=tab, lam_cv_min=lam_min); gain = res["levels"][lev - 1]["heldout_ms"] - rep["heldout_ms"]; log(f"level {lev} lam {lam} (cv min {lam_min})", rep["heldout_rms_mm"], rep["patch_ok_area"], "gain", gain)
        hb = copy.deepcopy(heldf); evalframes(sa, hb, zf); nd = null_test(sa, lev, lam, fa, hb, zf, nrep, 100 * lev + 7); q95 = float(np.quantile(nd, 0.95)); esc = bool(gain > q95)
        res["tests"][f"{lev - 1}->{lev}"] = dict(gain_m2=gain, null=nd, null_q95=q95, null_mean=float(np.mean(nd)), escalate=esc, tested_from_adopted=bool(adopted == lev - 1)); log(f"test {lev - 1}->{lev}: gain {gain:.3e} q95 {q95:.3e} escalate {esc}")
        if esc and adopted == lev - 1:
            adopted = lev
    sh, ff = st[adopted]; shape_a = copy.deepcopy(sh); fa = copy.deepcopy(ff); fit(shape_a, fa, zf); rep = report(shape_a, fa, heldf, lab, parea, zf); b = boot(shape_a); obs_nodes = np.unique(shape_a.tri[rep["observed"][lab]]); stdn = b["node_std"][obs_nodes]
    lock = dict(patch=bool(rep["patch_ok_area"] >= 0.95), node_std=bool((stdn <= 0.0005).mean() >= 0.90), support=bool(rep["support_gap_mm"] <= 0.3), inverted=bool(rep["inverted"] == 0))
    res.update(adopted=adopted, final={k: v for k, v in rep.items() if k != "observed"}, node_std_frac_ok=float((stdn <= 0.0005).mean()), node_std_p90_mm=1e3 * float(np.percentile(stdn, 90)), lock=lock, lock_pass=bool(all(lock.values())),
               cov_eig_sqrt=np.sqrt(np.maximum(b["eigval"], 0)).tolist(), mode_rms_mm=[1e3 * float(np.sqrt((m ** 2).sum(1).mean())) for m in b["modes"]], wall_s=time.time() - t0)
    poses = {}
    for n in pub["takes_fit"]:
        f0 = min([f for f in fa if f["take"] == n and f["kind"] == "G1"], key=lambda f: f["k"]); poses[n] = dict(R=f0["R"], t=f0["t"], k=f0["k"])
    res["poses"] = poses; np.save(out + "/shape.npy", shape_a.nodes()); np.savez(out + "/shape_cov.npz", g=shape_a.get(), cov=b["cov"], eigval=b["eigval"], eigvec=b["eigvec"], modes=b["modes"].astype(np.float32), node_std=b["node_std"], level=adopted)
    for lev in (1, 2, 3):
        np.save(out + f"/shape_level{lev}.npy", st[lev][0].nodes())
    jdump(res, out + "/result.json"); log("adopted", adopted, "lock", lock, "gap", rep["support_gap_mm"], "std ok", res["node_std_frac_ok"])
