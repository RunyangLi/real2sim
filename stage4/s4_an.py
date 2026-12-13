"""Stage 4 analyses on data and archived runs (CPU). Products: ~/r2s_pokeflex/stage4/out
    python s4_an.py rate        4A.1: rate dependence of the poke hysteresis (measured vs stage 3 g2 = 0.3 runs), random-intercept REML
    python s4_an.py d2          4A.2: D2 velocity checks (pose branches, fit windows, impulse consistency), D1 and D3 alongside
    python s4_an.py geo         4A.3: fused rounded-box fit (rest + flight frames), edge profile, top-height estimators and their bias
T6 and T7 are never read here.
"""
import os, sys, json, itertools, numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.spatial.transform import Rotation as Rot
from scipy import stats
HOME = os.path.expanduser("~/r2s_pokeflex"); S4 = HOME + "/stage4"; OUT = S4 + "/out"; S3 = HOME + "/stage3"; PH = HOME + "/phys"
os.makedirs(OUT, exist_ok=True); sys.path[:0] = [S4, PH]
import drop_data as DD
TRAPZ = getattr(np, "trapezoid", None) or np.trapz
MODE = sys.argv[1] if len(sys.argv) > 1 else "none"
DEV = (1, 2, 3, 4, 5, 8); FPS = 30.0; FPSD = 60.0


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


# ======================================================================================================== 4A.1 rate dependence
def loop_metrics(dep, F, kd):
    """Dissipation ratio D = 1 - W_unload / W_load, dF50 = (F_load - F_unload) at half the largest depth / peak, mean stick speeds (mm/s)
    over the 10-90 % depth band of each branch, largest depth (mm)."""
    dep = np.asarray(dep, float); F = np.asarray(F, float); dmax = dep[kd]; L = slice(0, kd + 1); U = slice(kd, len(dep))
    Wl = TRAPZ(np.clip(F[L], 0, None), dep[L]); Wu = -TRAPZ(np.clip(F[U], 0, None), dep[U])
    dl, fl = dep[L], F[L]; du, fu = dep[U][::-1], F[U][::-1]
    o1 = np.argsort(dl); o2 = np.argsort(du)
    f_l = np.interp(0.5 * dmax, dl[o1], fl[o1]); f_u = np.interp(0.5 * dmax, du[o2], fu[o2], left=0.0)
    def speed(d, sgn):
        dd = sgn * np.diff(d) * FPS; mid = 0.5 * (d[1:] + d[:-1]); m = (mid >= 0.1 * dmax) & (mid <= 0.9 * dmax)
        return float(dd[m].mean()) if m.any() else np.nan
    return dict(D=float(1.0 - Wu / Wl), dF50=float((f_l - f_u) / F.max()), v_load=speed(dep[L], 1.0), v_unload=speed(dep[U], -1.0), dmax=float(dmax),
                unload_end_depth=float(dep[-1]))


def reml(y, X, grp):
    """Random-intercept linear mixed model, REML; returns beta, se, sigma2_e, ratio sigma2_u / sigma2_e."""
    y = np.asarray(y, float); X = np.asarray(X, float); n, p = X.shape; G = [np.flatnonzero(grp == g) for g in np.unique(grp)]

    def parts(r):
        XtVX = np.zeros((p, p)); XtVy = np.zeros(p); ytVy = 0.0; ld = 0.0
        for ix in G:
            m = len(ix); Xg, yg = X[ix], y[ix]; c = r / (1.0 + r * m); sx = Xg.sum(0); sy = yg.sum()
            XtVX += Xg.T @ Xg - c * np.outer(sx, sx); XtVy += Xg.T @ yg - c * sx * sy; ytVy += yg @ yg - c * sy * sy; ld += np.log1p(r * m)
        return XtVX, XtVy, ytVy, ld

    def nll(lr):
        r = np.exp(lr); A, b, c, ld = parts(r); beta = np.linalg.solve(A, b); Q = c - beta @ b; s2 = Q / (n - p)
        return 0.5 * ((n - p) * np.log(s2) + ld + np.linalg.slogdet(A)[1])
    opt = minimize_scalar(nll, bounds=(-12.0, 6.0), method="bounded"); r = float(np.exp(opt.x))
    if nll(-30.0) <= opt.fun:
        r = 0.0
    A, b, c, ld = parts(r); beta = np.linalg.solve(A, b); s2 = (c - beta @ b) / (n - p); cov = s2 * np.linalg.inv(A)
    return beta, np.sqrt(np.diag(cov)), float(s2), r


def fit_rate(rows, key):
    y = np.array([r[key] for r in rows]); X = np.c_[np.ones(len(rows)), [r["v_load"] / 100 for r in rows], [r["v_unload"] / 100 for r in rows], [r["dmax"] / 10 for r in rows]]
    grp = np.array([r["take"] for r in rows]); beta, se, s2, ratio = reml(y, X, grp); df = len(rows) - 4 - 1; t = stats.t.ppf(0.975, df)
    names = ["b0", "b_vload_per100mmps", "b_vunload_per100mmps", "b_dmax_per10mm"]
    return {nm: dict(est=float(b), se=float(s), ci=[float(b - t * s), float(b + t * s)]) for nm, b, s in zip(names, beta, se)} | dict(sigma2_e=s2, ratio_u_e=ratio, n=len(rows), df=df)


if MODE == "rate":
    A = json.load(open(f"{S3}/out/arch_c9b.json")); tags = ("a11_g0.3", "a8_g0.3", "a5_g0.3")
    meas, sims = [], {t: [] for t in tags}; seen = set()
    for o in A:
        if o.get("failed"):
            continue
        key = (o["take"], o["poke"]); dep = np.asarray(o["dep"]); kd = int(o["kd"])
        if key not in seen:
            seen.add(key); meas.append(dict(take=o["take"], poke=o["poke"], **loop_metrics(dep, np.asarray(o["Fm"]), kd)))
        if o["tag"] in tags:
            sims[o["tag"]].append(dict(take=o["take"], poke=o["poke"], **loop_metrics(dep, np.asarray(o["Fs0"]), kd)))
    meas.sort(key=lambda r: (r["take"], r["poke"]))
    for t in tags:                                                                                     # same speeds as the data (same stick path)
        mm = {(r["take"], r["poke"]): r for r in meas}
        for r in sims[t]:
            r["v_load"], r["v_unload"], r["dmax"] = mm[(r["take"], r["poke"])]["v_load"], mm[(r["take"], r["poke"])]["v_unload"], mm[(r["take"], r["poke"])]["dmax"]
    res = dict(n_pokes=len(meas), rows_meas=meas, rows_sim=sims, fits={})
    for key in ("D", "dF50"):
        res["fits"][f"meas_{key}"] = fit_rate(meas, key)
        for t in tags:
            res["fits"][f"{t}_{key}"] = fit_rate(sims[t], key)
        bm = res["fits"][f"meas_{key}"]["b_vload_per100mmps"]; bs = res["fits"][f"a11_g0.3_{key}"]["b_vload_per100mmps"]["est"]
        res["fits"][f"verdict_{key}"] = dict(meas_ci_has_0=bool(bm["ci"][0] <= 0 <= bm["ci"][1]), meas_ci_has_sim=bool(bm["ci"][0] <= bs <= bm["ci"][1]))
    vs = np.array([r["v_load"] for r in meas]); vu = np.array([r["v_unload"] for r in meas]); dm = np.array([r["dmax"] for r in meas])
    res["ranges"] = dict(v_load=[float(vs.min()), float(vs.max())], v_unload=[float(vu.min()), float(vu.max())], dmax=[float(dm.min()), float(dm.max())],
                         D_meas=[float(min(r["D"] for r in meas)), float(max(r["D"] for r in meas))], D_a11=[float(min(r["D"] for r in sims["a11_g0.3"])), float(max(r["D"] for r in sims["a11_g0.3"]))])
    jdump(res, f"{OUT}/rate4a1.json")
    print("ranges", {k: np.round(v, 2).tolist() for k, v in res["ranges"].items()})
    for k, v in res["fits"].items():
        if k.startswith("verdict"):
            print(k, v)
        else:
            print(k, {nm: (round(x["est"], 4), [round(c, 4) for c in x["ci"]]) for nm, x in v.items() if isinstance(x, dict)}, "ratio", round(v["ratio_u_e"], 3))

# ======================================================================================================== 4A.2 D2 velocity
CUBE_SYM = [np.array(m) for m in {tuple(map(tuple, Rot.from_rotvec(np.pi / 2 * np.array(a) * k).as_matrix().round(6))) for a in
            [(1, 0, 0), (0, 1, 0), (0, 0, 1)] for k in range(4)}]


def all24():
    out = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for i in range(3):
                M[i, p[i]] = s[i]
            if np.linalg.det(M) > 0:
                out.append(M)
    return out


SYM = all24()


def ang(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def linfit_v(t, X, g=None):
    """Velocity at the first time of the window from a fit x = x0 + v t (+ quadratic term -g/2 t^2 on z when g is given)."""
    A = np.c_[np.ones(len(t)), t]; V = []
    for k in range(3):
        y = X[:, k] + (0.5 * g * t ** 2 if (g is not None and k == 2) else 0.0); V.append(np.linalg.lstsq(A, y, rcond=None)[0][1])
    return np.array(V)


if MODE == "d2":
    import drop_sim as DS
    Pz = np.load(f"{PH}/takes/drop_poses.npz"); FL = np.load(f"{PH}/takes/drop_flight.npz"); g = float(FL["g_eff"]); M9 = np.load(f"{PH}/takes/dice_mesh_u9.npz")
    Ib = DS.DropSim(M9["V"], M9["T"], 0.140).inertia(); H9, R9 = M9["H"].astype(float), float(M9["RAD"]); m = 0.140; res = {}
    for i in range(3):
        R_, t_, low = Pz[f"R{i}"], Pz[f"t{i}"], Pz[f"low{i}"]; segs = [(int(a), int(b)) for (d, a, b) in FL["meta"] if int(d) == i]
        (a0, b0), (a1, b1) = segs[0], segs[1]; kimp = b0 + int(np.argmin(low[b0:a1 + 1])); zf = float(FL["zf"][i]) if "zf" in FL.files else 0.0
        jumps = [ang(R_[j], R_[j + 1]) for j in range(a0, b1)]
        al = [R_[a0]]                                                                                    # continuity-aligned orientations
        for j in range(a0 + 1, b1 + 1):
            al.append(min((R_[j] @ S for S in SYM), key=lambda Rr: ang(al[-1], Rr)))
        jumps_al = [ang(al[k], al[k + 1]) for k in range(len(al) - 1)]
        tpre = (np.arange(a0, b0 + 1) - b0) / FPSD; tpo = (np.arange(a1, b1 + 1) - a1) / FPSD
        pre = {n: linfit_v(tpre[-n:], t_[b0 - n + 1:b0 + 1], g).tolist() for n in (3, 4, 6, 8) if n <= len(tpre)}
        post = {n: linfit_v(tpo[:n], t_[a1:a1 + n], g).tolist() for n in (3, 4, 6, 8, len(tpo)) if n <= len(tpo)}
        vpre = np.array(pre[min(6, max(pre))]); vpost = np.array(post[min(6, max(post))])
        # extrapolate both to the impact frame with ballistic motion (drag neglected over a few frames)
        vpre_i = vpre + np.array([0, 0, -g * (kimp - b0) / FPSD]); vpost_i = vpost + np.array([0, 0, g * (a1 - kimp) / FPSD])
        dv = vpost_i - vpre_i; Jt = m * np.linalg.norm(dv[:2]); Jn = m * dv[2]
        from drop_eval import DropProblem
        w_pre = DropProblem._spin_fit(np.array(al[b0 - a0 - 5:b0 - a0 + 1]))[1]; w_post = DropProblem._spin_fit(np.array(al[a1 - a0:a1 - a0 + 6])[::-1])[1] * -1.0
        Rk = al[kimp - a0]; Iw = Rk @ Ib @ Rk.T; dL = Iw @ (w_post - w_pre); J = m * dv
        rmin = np.cross(J, dL) / (J @ J)                                                                 # contact point (from the COM) closest to the COM with r x J = dL
        lowp = Rk @ (-np.sign(Rk[2, :]) * (H9 - R9)) - np.array([0.0, 0.0, R9])                           # lowest point of the rounded box, from the COM
        u = J / np.linalg.norm(J); dline = np.linalg.norm(np.cross(lowp - rmin, u))
        res[f"D{i + 1}"] = dict(frames=dict(pre=[a0, b0], post=[a1, b1], impact=kimp), max_raw_jump_deg=float(max(jumps)), max_aligned_jump_deg=float(max(jumps_al)),
                                raw_jump_frames=[int(a0 + k) for k, x in enumerate(jumps) if x > 30], v_pre_windows=pre, v_post_windows=post,
                                v_pre_imp=vpre_i.tolist(), v_post_imp=vpost_i.tolist(), dv=dv.tolist(), Jt_over_Jn=float(Jt / Jn), w_pre=w_pre.tolist(), w_post=w_post.tolist(),
                                dL=dL.tolist(), r_contact_min_mm=(1e3 * rmin).tolist(), contact_line_to_lowest_point_mm=float(1e3 * dline),
                                rms_fit_mm=float(1e3 * np.median(Pz[f"e{i}"][a0:b1 + 1])) if f"e{i}" in Pz.files else None)
        print(f"D{i + 1}", json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in res[f"D{i + 1}"].items() if k not in ("v_pre_windows", "v_post_windows")}, default=float)[:900], flush=True)
        print("   v_pre windows", {k: np.round(v, 3).tolist() for k, v in pre.items()}, "| v_post windows", {k: np.round(v, 3).tolist() for k, v in post.items()}, flush=True)
    jdump(res, f"{OUT}/d2_4a2.json")

# ======================================================================================================== 4A.3 geometry
PERMS = list(itertools.permutations(range(3)))


def sdf_res(x, pts, R0, h, r):
    R = R0 @ Rot.from_rotvec(x[:3]).as_matrix(); return DD.rbox_sdf((pts - x[3:6]) @ R, h, r)


def fit_pose_h(pts, R0, t0, h, r):
    s = least_squares(sdf_res, np.r_[0.0, 0.0, 0.0, t0], args=(pts, R0, h, r), loss="soft_l1", f_scale=0.002)
    R = R0 @ Rot.from_rotvec(s.x[:3]).as_matrix(); d = sdf_res(s.x, pts, R0, h, r); return R, s.x[3:6], d


def surf_height(R, t, h, r, xy, ztop=0.4):
    """Height of the fitted rounded-box surface above (x, y): bisection on the signed distance along a vertical line."""
    f = lambda z: DD.rbox_sdf(((np.array([[xy[0], xy[1], z]]) - t) @ R), h, r)[0]
    lo, hi = float(t[2]), ztop
    if f(lo) > 0:
        return np.nan
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


if MODE == "geo":
    from poke_real import load_take
    from poke_obj import split_by_force
    M9 = np.load(f"{PH}/takes/dice_mesh_u9.npz"); h = M9["H"].astype(float).copy(); r = float(M9["RAD"]); rng = np.random.default_rng(0)
    frames = []                                                                                           # (source, id, points, R, t)
    pokes = []
    for n in DEV:
        tk = load_take(f"{PH}/takes/FoamDice_T{n}.npz"); pts = np.load(f"{PH}/takes/FoamDice_T{n}_frames.npz")["pts"].astype(float)
        runs = split_by_force(tk["F"][:, 2])
        if runs[0][0] == 0 and (tk["F"][0, 2] - np.median(tk["F"][:, 2]) > 2.0 or tk["tip"][0, 2] < tk["top"][0] + 0.002):
            runs.pop(0)
        R0, t0, _, _ = DD.init_pose(pts[runs[0][0]], h, r)
        for j, (i0, i1) in enumerate(runs):
            fr = np.arange(i0, i1 + 1); kdi = i0 + int(np.argmin(tk["tip"][fr, 2]))
            for f in (i0 - 1, i0):
                if f >= 0:
                    R0, t0, _, _ = DD.fit_pose(pts[f], h, r, R0, t0); frames.append(dict(src="rest", key=f"T{n}f{f}", P=pts[f], R=R0, t=t0, perm=(0, 1, 2)))
            pokes.append(dict(take=n, poke=j + 1, i0=i0, P=pts[i0], xy=tk["tip"][kdi, :2], fidx=len(frames) - 1))
    Pz = np.load(f"{PH}/takes/drop_poses.npz"); FL = np.load(f"{PH}/takes/drop_flight.npz"); drops = DD.load_drops(f"{PH}/takes/FoamDice_drops.npz")
    for i, dr in enumerate(drops):
        for (d_, a, b) in FL["meta"]:
            if int(d_) == i:
                for f in range(int(a), int(b) + 1):
                    frames.append(dict(src="flight", key=f"D{i + 1}f{f}", P=dr["pts"][f], R=Pz[f"R{i}"][f], t=Pz[f"t{i}"][f], perm=(0, 1, 2)))
    print("frames", len(frames), "rest", sum(f["src"] == "rest" for f in frames), "flight", sum(f["src"] == "flight" for f in frames), flush=True)
    sub = {id(F): F["P"][rng.choice(len(F["P"]), min(1200, len(F["P"])), replace=False)] for F in frames}

    def shape_fit(Fs, h, r):
        Q = np.concatenate([np.abs(((sub[id(F)] - F["t"]) @ F["R"])[:, list(F["perm"])]) for F in Fs])        # body frame, canonical axes, folded
        res = lambda x: DD.rbox_sdf(Q, x[:3], x[3])
        s = least_squares(res, np.r_[h, r], loss="soft_l1", f_scale=0.002, bounds=([0.06, 0.06, 0.06, 0.004], [0.09, 0.09, 0.09, 0.07]))
        cov = np.linalg.inv(s.jac.T @ s.jac) * np.mean(res(s.x) ** 2)
        return s.x[:3].copy(), float(s.x[3]), np.sqrt(np.diag(cov)), float(np.sqrt(np.mean(res(s.x) ** 2)))

    hist = []
    for it in range(6):
        for F in frames:                                                                                  # pose and axis assignment
            best = None
            for p in PERMS:
                hp = h[list(p)]                                                                            # frame axis k carries canonical axis p[k]
                R, t, d = fit_pose_h(sub[id(F)], F["R"], F["t"], hp, r); e = float(np.sqrt(np.mean(np.minimum(d ** 2, 0.01 ** 2))))
                if best is None or e < best[0]:
                    best = (e, R, t, p)
            F["e"], F["R"], F["t"], F["perm"] = best[0], best[1], best[2], tuple(int(q) for q in np.argsort(best[3]))
        h_new, r_new, se, rms = shape_fit(frames, h, r); dmax = 1e3 * max(np.abs(h_new - h).max(), abs(r_new - r)); h, r = h_new, r_new
        hist.append(dict(it=it, L_mm=(2e3 * h).tolist(), r_mm=1e3 * r, change_mm=dmax, rms_mm=1e3 * rms)); print(hist[-1], flush=True)
        if dmax < 0.05:
            break
    res = dict(iterations=hist, L_mm=(2e3 * h).tolist(), r_mm=1e3 * r, se_L_mm=(2e3 * se[:3]).tolist(), se_r_mm=1e3 * se[3], rms_mm=hist[-1]["rms_mm"])
    for src in ("rest", "flight"):                                                                        # split fits and leave-one-source-out spread
        hs, rs, _, rm = shape_fit([F for F in frames if F["src"] == src], h, r); res[f"only_{src}"] = dict(L_mm=(2e3 * hs).tolist(), r_mm=1e3 * rs, rms_mm=1e3 * rm)
    groups = sorted({F["key"].split("f")[0] for F in frames}); loo = []
    for gk in groups:
        hs, rs, _, _ = shape_fit([F for F in frames if F["key"].split("f")[0] != gk], h, r); loo.append(np.r_[2e3 * hs, 1e3 * rs])
    loo = np.array(loo); nG = len(groups); res["jackknife_se_mm"] = dict(L=(np.sqrt((nG - 1) / nG * ((loo[:, :3] - loo[:, :3].mean(0)) ** 2).sum(0))).tolist(),
                                                                       r=float(np.sqrt((nG - 1) / nG * ((loo[:, 3] - loo[:, 3].mean()) ** 2).sum())), groups=groups)
    # edge profile: straight edge segments, distance from the arc centre against the angle
    Q = np.concatenate([np.abs(((F["P"] - F["t"]) @ F["R"])[:, list(F["perm"])]) for F in frames]); prof = {}
    for c in range(3):
        a, b = [k for k in range(3) if k != c]; u = Q[:, a] - (h[a] - r); w = Q[:, b] - (h[b] - r); m = (u > 0) & (w > 0) & (Q[:, c] < h[c] - r - 0.005)
        rho = np.hypot(u[m], w[m]); th = np.degrees(np.arctan2(w[m], u[m])); bins = np.arange(0, 91, 10); rows = []
        for lo_, hi_ in zip(bins[:-1], bins[1:]):
            s_ = (th >= lo_) & (th < hi_)
            rows.append(dict(theta=[int(lo_), int(hi_)], n=int(s_.sum()), dev_median_mm=float(1e3 * np.median(rho[s_] - r)) if s_.sum() > 20 else None,
                             dev_iqr_mm=float(1e3 * np.subtract(*np.percentile(rho[s_] - r, [75, 25]))) if s_.sum() > 20 else None))
        prof[f"edge_along_{c}"] = rows
    res["edge_profile"] = prof
    devs = [x["dev_median_mm"] for v in prof.values() for x in v if x["dev_median_mm"] is not None]; res["edge_max_abs_dev_mm"] = float(max(np.abs(devs)))
    # top height under the stick: three estimators, and their bias on synthetic surfaces carrying the frame's own residuals
    rows = []
    for pk in pokes:
        F = frames[pk["fidx"]]; hp = h[np.argsort(F["perm"])]
        R, t, d = fit_pose_h(F["P"], F["R"], F["t"], hp, r); xy = pk["xy"]; P = F["P"]; near = np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]) < 0.015
        z_sdf = surf_height(R, t, hp, r, xy); z_med = float(np.median(P[near, 2])); z_p90 = float(np.percentile(P[near, 2], 90))
        # synthetic: project the frame's points onto the fitted surface, add residuals resampled from this frame, apply the estimators
        q = (P - t) @ R; eps = 1e-5; g_ = np.stack([(DD.rbox_sdf(q + eps * np.eye(3)[k], hp, r) - DD.rbox_sdf(q - eps * np.eye(3)[k], hp, r)) / (2 * eps) for k in range(3)], 1)
        g_ /= np.linalg.norm(g_, axis=1, keepdims=True); qs = q - d[:, None] * g_; bias = []
        for rep in range(20):
            Ps = (qs + rng.choice(d, len(d))[:, None] * g_) @ R.T + t; nr = np.hypot(Ps[:, 0] - xy[0], Ps[:, 1] - xy[1]) < 0.015
            ztrue = surf_height(R, t, hp, r, xy); Rr, tr, _ = fit_pose_h(Ps[rng.choice(len(Ps), min(1500, len(Ps)), replace=False)], R, t, hp, r)
            bias.append([surf_height(Rr, tr, hp, r, xy) - ztrue, np.median(Ps[nr, 2]) - ztrue, np.percentile(Ps[nr, 2], 90) - ztrue])
        bias = 1e3 * np.array(bias)
        rows.append(dict(take=pk["take"], poke=pk["poke"], n_near=int(near.sum()), z_sdf=1e3 * z_sdf, z_med=1e3 * z_med, z_p90=1e3 * z_p90, resid_rms_mm=float(1e3 * np.sqrt(np.mean(d ** 2))),
                         bias_sdf_mm=float(bias[:, 0].mean()), bias_med_mm=float(bias[:, 1].mean()), bias_p90_mm=float(bias[:, 2].mean()),
                         bias_sd_mm=bias.std(0).tolist()))
        print(rows[-1]["take"], rows[-1]["poke"], {k: round(v, 2) for k, v in rows[-1].items() if isinstance(v, float)}, flush=True)
    res["top_rows"] = rows
    A = np.array([[r_["z_med"] - r_["z_sdf"], r_["z_p90"] - r_["z_sdf"], r_["bias_sdf_mm"], r_["bias_med_mm"], r_["bias_p90_mm"]] for r_ in rows])
    res["top_summary_mm"] = dict(med_minus_sdf=[float(np.mean(A[:, 0])), float(np.std(A[:, 0], ddof=1))], p90_minus_sdf=[float(np.mean(A[:, 1])), float(np.std(A[:, 1], ddof=1))],
                                 bias_sdf=[float(np.mean(A[:, 2])), float(np.std(A[:, 2], ddof=1))], bias_med=[float(np.mean(A[:, 3])), float(np.std(A[:, 3], ddof=1))],
                                 bias_p90=[float(np.mean(A[:, 4])), float(np.std(A[:, 4], ddof=1))])
    vert = [int(np.argsort(F["perm"])[int(np.argmax(np.abs(F["R"][2, :])))]) for F in frames if F["src"] == "rest"]
    res["rest_vertical_canonical_axis_counts"] = {str(k): vert.count(k) for k in range(3)}
    res["poses"] = {F["key"]: dict(R=F["R"], t=F["t"], perm=F["perm"], e_mm=1e3 * F["e"]) for F in frames}
    jdump(res, f"{OUT}/geo4a3.json")
    print("L", np.round(res["L_mm"], 2), "r", round(res["r_mm"], 2), "jk se", np.round(res["jackknife_se_mm"]["L"], 2), round(res["jackknife_se_mm"]["r"], 2),
          "| rest", np.round(res["only_rest"]["L_mm"], 2), round(res["only_rest"]["r_mm"], 2), "| flight", np.round(res["only_flight"]["L_mm"], 2), round(res["only_flight"]["r_mm"], 2))
    print("edge max |dev|", round(res["edge_max_abs_dev_mm"], 2), "| top", {k: np.round(v, 2).tolist() for k, v in res["top_summary_mm"].items()})

# ======================================================================================================== 4B: archives, two-pass scaling, cross-validation
if MODE in ("reg41", "arch4", "c", "cv4", "screen", "curves4"):
    _argv = sys.argv; sys.argv = ["s3_an.py", "none"]; sys.path[:0] = [S3, HOME + "/stage2"]
    import s3_an as A3
    sys.argv = _argv
    A2 = A3.A2
    G4 = json.load(open(f"{OUT}/geo4a3.json")); HF = 0.5e-3 * np.asarray(G4["L_mm"], float); RF = 1e-3 * float(G4["r_mm"]); POSES = G4["poses"]
    MESHES = {}

    def mesh_obs(key):
        if key not in MESHES:
            M = np.load(f"{PH}/takes/dice_mesh_u9.npz") if key == "u9" else np.load(f"{OUT}/mesh_{key}.npz")
            MESHES[key] = (M["V"], M["T"], A2.observe_mesh(M["V"], M["tri"]))
        return MESHES[key]

    def top_sdf(n, i0, xy):
        """New top estimate (4A.3): fused-shape surface height above xy in the pose fitted at the first frame of the poke."""
        P_ = POSES[f"T{n}f{i0}"]; R_ = np.asarray(P_["R"]); t_ = np.asarray(P_["t"]); hp = HF[np.argsort(P_["perm"])]
        return surf_height(R_, t_, hp, RF, xy)

    def pm4(n, D, key):
        tk, pts = A2.take(n); Fraw = tk["F"][:, 2]; nfa = len(Fraw); V, T, OBS = mesh_obs(key)
        f0, i0, i1 = int(D["f0"]), int(D["i0"]), int(D["i1"]); tips = D["tips"]; axes = D["axes"]; fr = np.arange(i0, i1 + 1); z = tips[fr - f0, 2]
        kd = int(np.argmin(z)); kdi = i0 + kd; xy = tips[kdi - f0, :2]
        s_rest = top_sdf(n, i0, xy); dep = 1e3 * (s_rest - z); pre = tk["F"][max(i0 - 3, 0):i0 + 2, 2].mean()
        Fs0 = D["F"][fr - f0, 2]; Fm = np.interp(fr - A2.DHAT * A2.FPS, np.arange(nfa), Fraw) - pre
        X = np.asarray(D["Xkd"], float); pd = A2.ringstats(pts[kdi], xy); ps = A2.ringstats(OBS(X, kdi), xy); dprof = ps[:, :2] - pd[:, :2]
        o = dict(take=n, i0=i0, i1=i1, kd=kd, dep=dep, Fs0=Fs0, Fm=Fm, prof=float(1e3 * np.nanmedian(dprof[A2.m5080, 0])), prof_rings_mm=1e3 * dprof[:, 0],
                 jmin=float(np.min(D["jmin_fr"])), inv_ml=float(1e6 * np.max(D["invvol_fr"])), s_rest_mm=1e3 * s_rest,
                 D_meas=loop_metrics(dep, Fm, kd)["D"], D_sim=loop_metrics(dep, Fs0, kd)["D"])
        if "erec" in D:
            E = D["erec"]; k = fr - f0; kp = k[int(np.argmax(Fs0))]; L = [j for j in k if j <= kp and D["F"][j, 2] > 2.0]
            o["ke_ie_max"] = float((E[L, 1] / np.maximum(E[L, 0], 1e-30)).max()) if L else np.nan
        o["ringfrac"] = A3.ring_fraction(xy, np.asarray(D["pose_R"]), np.asarray(D["pose_p"]), np.asarray(D["H"], float), float(D["RAD"]))
        o["dent_valid"] = bool(o["ringfrac"] >= A3.RING_MIN)
        return o

    def arch4(fn):
        Z = np.load(fn); n = int(Z["take"]); key = str(Z["mesh"]); cands = json.loads(str(Z["cands"])); runs = Z["runs"]; pnum = list(Z["pnum"]); f0 = int(Z["f0"]); out = []
        for j in Z["js"]:
            p = int(pnum[j]); i0, i1 = map(int, runs[j])
            for k, cd in enumerate(cands):
                base = dict(tag=cd["tag"], take=n, poke=p, cand=cd)
                if 0 <= int(Z["failed"][k]) <= i1 - f0:
                    out.append(dict(base, failed=True, fail_frame=int(Z["failed"][k]) + f0)); continue
                D = dict(F=Z["F"][k], f0=f0, i0=i0, i1=i1, tips=Z["tips"], axes=Z["axes"], erec=Z["erec"][k], Xkd=Z[f"Xkd_p{p}"][k], jmin_fr=Z[f"jmin_p{p}"][k],
                         invvol_fr=Z[f"inv_p{p}"][k], pose_R=Z[f"poseR_p{p}"], pose_p=Z[f"posep_p{p}"], H=Z["H"], RAD=Z["RAD"])
                o = pm4(n, D, key); o.update(base, madd_max=float(Z["madd_frac"][k][i0 - f0:i1 - f0 + 1].max()), tilt_max_deg=A3.tilt_series(Z["R"][k], max(i0 - f0, 0), i1 - f0),
                                            peak_sim=float(o["Fs0"].max())); out.append(o)
        return out

    def load4(names):
        A = []
        for g in names:
            A += json.load(open(f"{OUT}/arch4_{g}.json"))
        for o in A:
            for k in ("dep", "Fs0", "Fm", "prof_rings_mm"):
                if k in o:
                    o[k] = np.asarray(o[k], float)
        return A

    def tm5(recs, c):
        F = [A3.fmet(o, c) for o in recs]; J = [A3.jp(o, c)[0] for o in recs]; dv = [abs(o["prof"]) for o in recs if o.get("dent_valid")]
        return dict(dent=float(np.mean(dv)) if dv else None, n_dent=len(dv), slope=float(np.mean([abs(f["dslope"]) for f in F])), sep=float(np.mean([abs(f["dsep"]) for f in F])),
                    rms_load=float(np.mean([f["rms_load"] for f in F])), rms_unload=float(np.mean([f["rms_unload"] for f in F])), J=float(np.mean(J)), n=len(recs),
                    dD=float(np.mean([o["D_sim"] - o["D_meas"] for o in recs])))

    def crit5(m):
        ok = dict(dent=(m["dent"] is None) or m["dent"] <= 3.0, slope=m["slope"] <= 0.3, sep=m["sep"] <= 15.0, rms_load=m["rms_load"] <= 5.0, rms_unload=m["rms_unload"] <= 5.0)
        return ok, bool(all(ok.values()))

if MODE == "reg41":
    a = A3.short(A2.poke_metrics(f"{OUT}/reg41_v3.npz", scale=True)); b = A3.short(A2.poke_metrics(f"{OUT}/reg41_v4.npz", scale=True)); d = A3.compare(b, a)
    jdump(dict(v3=a, v4=b, diff=d), f"{OUT}/reg41.json"); print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items()})

elif MODE == "arch4":
    for g in sys.argv[2:]:
        A = []
        for n in DEV:
            fn = f"{OUT}/tk_{g}_T{n}.npz"
            if os.path.exists(fn):
                A += arch4(fn); print(g, n, len(A), flush=True)
        jdump(A, f"{OUT}/arch4_{g}.json")

elif MODE == "c":                                                                                      # pass 1 -> pass 2 spec: stress scale x c (all pokes of the run)
    g = sys.argv[2]; A = [o for o in load4([g]) if not o.get("failed")]; spec = json.load(open(f"{OUT}/spec_{g}.json")); out = []
    for cd in spec["cands"]:
        recs = [o for o in A if o["tag"] == cd["tag"]]; c = A3.ls_scale(recs) if recs else float("nan"); nc = dict(cd); nc["hmu"] = cd["hmu"] * c; nc["c_pass1"] = c; out.append(nc)
        print(cd["tag"], "c %.4f" % c, "hmu %.1f -> %.1f" % (cd["hmu"], nc["hmu"]), flush=True)
    jdump(dict(spec, cands=out, pass1=g), f"{OUT}/spec_{g}2.json")

elif MODE in ("cv4", "screen"):
    names = sys.argv[2:]; A = load4(names); TK_ = [int(x) for x in os.environ.get('TK', '').split(',') if x]; TG_ = [x for x in os.environ.get('TAGS', '').split(',') if x]
    A = [o for o in A if (not TK_ or o['take'] in TK_) and (not TG_ or o['tag'] in TG_)]; failed = sorted({(o["tag"], o["take"], o["poke"]) for o in A if o.get("failed")}); bad = {f[0] for f in failed}
    A = [o for o in A if o["tag"] not in bad]; tags = list(dict.fromkeys(o["tag"] for o in A)); takes = sorted({o["take"] for o in A})
    R_ = {t: {n: [o for o in A if o["tag"] == t and o["take"] == n] for n in takes} for t in tags}; cand = {o["tag"]: o["cand"] for o in A}
    res = dict(runs=names, failed=failed, takes=takes, cands={}, valid_dent=sorted({f"T{o['take']}p{o['poke']}" for o in A if o.get("dent_valid")}))

    def fitJ(t, tk_):
        recs = [o for n in tk_ for o in R_[t][n]]; c = A3.ls_scale(recs); return c, float(np.mean([tm5(R_[t][n], c)["J"] for n in tk_]))
    for t in tags:
        c, J = fitJ(t, takes); m = tm5([o for n in takes for o in R_[t][n]], c); cd = cand[t]; g1 = cd.get("g1", 0.4)
        e0 = cd["hmu"] * c * ((1.0 / cd["ha"] + cd.get("eta", 0.0)) if cd.get("law", 0) == 1 else 2.0)
        res["cands"][t] = dict(cand=cd, c=c, J=J, scale_eq_kPa=c * cd["hmu"] * (1 - g1) / 1e3, E0_eq_kPa=e0 * (1 - g1) / 1e3, per_take_J={n: tm5(R_[t][n], c)["J"] for n in takes},
                               dent_valid=[o["prof"] for n in takes for o in R_[t][n] if o.get("dent_valid")], slope_signed=float(np.mean([A3.fmet(o, c)["dslope"] for n in takes for o in R_[t][n]])),
                               sep_signed=float(np.mean([A3.fmet(o, c)["dsep"] for n in takes for o in R_[t][n]])), jmin=float(min(o["jmin"] for n in takes for o in R_[t][n])),
                               inv_ml_max=float(max(o["inv_ml"] for n in takes for o in R_[t][n])), madd_max=float(max(o["madd_max"] for n in takes for o in R_[t][n])), J_pokes=m["J"], **{k_: v_ for k_, v_ in m.items() if k_ != "J"})
        r_ = res["cands"][t]
        print(f"{t}: J {J:.2f} c {c:.3f} eq {r_['scale_eq_kPa']:.2f} kPa E0eq {r_['E0_eq_kPa']:.1f} | rmsL {m['rms_load']:.2f} rmsU {m['rms_unload']:.2f} slope {m['slope']:.3f} ({r_['slope_signed']:+.3f}) "
              f"sep {m['sep']:.1f} ({r_['sep_signed']:+.1f}) dent {np.round(r_['dent_valid'], 1).tolist()} dD {m['dD']:+.3f} | jmin {r_['jmin']:.2f} inv {r_['inv_ml_max']:.1f}", flush=True)
    res["best_all"] = min(tags, key=lambda t: res["cands"][t]["J"])
    if MODE == "cv4":
        res["folds"] = []
        for h in takes:
            tr = [n for n in takes if n != h]; fits = {t: fitJ(t, tr) for t in tags}; b = min(tags, key=lambda t: fits[t][1]); c = fits[b][0]
            m = tm5(R_[b][h], c); ok, allok = crit5(m)
            res["folds"].append(dict(held_out=h, best=b, c=c, J_train=fits[b][1], held=m, ok=ok, pass_=allok))
            print(f"fold T{h}: {b} c {c:.3f} | dent {m['dent']} slope {m['slope']:.3f} sep {m['sep']:.1f} rmsL {m['rms_load']:.2f} rmsU {m['rms_unload']:.2f} | pass {allok}", flush=True)
        res["n_pass"] = sum(f["pass_"] for f in res["folds"]); res["adopt"] = res["n_pass"] >= 5
        res["per_criterion"] = {k: sum(f["ok"][k] for f in res["folds"]) for k in ("dent", "slope", "sep", "rms_load", "rms_unload")}
        res["per_take_best"] = {n: min(tags, key=lambda t: fitJ(t, [n])[1]) for n in takes}
        print("pass", res["n_pass"], "/", len(takes), res["per_criterion"], "| per take", res["per_take_best"], "| best all", res["best_all"])
    jdump(res, f"{OUT}/an4_{MODE}_{'_'.join(names)}.json")

elif MODE == "curves4":                                                                                # curves of one candidate for figures
    names = sys.argv[3:]; tag = sys.argv[2]; A = [o for o in load4(names) if o["tag"] == tag and not o.get("failed")]; c = A3.ls_scale(A)
    jdump(dict(tag=tag, c=c, pokes=[dict(take=o["take"], poke=o["poke"], dep=o["dep"], Fm=o["Fm"], Fs=c * o["Fs0"], kd=o["kd"], prof_rings_mm=o["prof_rings_mm"],
                                        dent_valid=o["dent_valid"], prof=o["prof"]) for o in A]), f"{OUT}/curves4_{tag}.json"); print(len(A), "pokes, c", c)
