"""Stage 1A: data-side corrections (measured data, stage 0 outputs and the earlier anchored production run; no new simulation).
Development takes only (T1 T2 T3 T4 T5 T8); the semi-blind takes T6 and T7 are never opened.
  1A.1  time offset D (force leads pose by D > 0) and static offset s per poke, from
            loading:   tip height above the rest surface when the force leaves the baseline   o_in  = s + v_in  * D
            unloading: tip height above the rest surface when the force returns to it        o_out = s - v_out * D
        per poke, per take and pooled (least squares), and from the loading branch alone (o_in against v_in across pokes).
  1A.2  per-poke force scale (measured / simulated, least squares over the poke) with the measured force shifted by D in {0, D_hat, 2 frames};
        Spearman correlations with depth, distance to the side face, eccentricity, loading speed, order in the take; linear model R^2.
  1A.3  T8 table height: fitted rest-pose low point above the table plane used by the simulation; change of the simulated indentation depth.
  1A.4  drops D1-D3: pre-impact v and omega from the 6 window variants against the start state used by the simulation; D2 start-pose +-2 deg
        effect on the post-impact horizontal velocity vector.
  1A.5  equivalent contact point: all contact impulse acting at one point r_c = (x, y, -h) relative to the centre of mass (h = centre height above
        the lowest point at touch-down); x, y from the horizontal components of L = r_c x P, residual of the vertical component; |P_t| / |P_n|.
        Data and simulation (stage 0 runs, same pipeline); simulation checked against the hook records (normal / tangential split).
Output: ~/r2s_pokeflex/stage1/out/data1a.json and data1a.npz
"""
import os, sys, json, numpy as np
PH = os.path.expanduser("~/r2s_pokeflex/phys"); S0 = os.path.expanduser("~/r2s_pokeflex/stage0"); S1 = os.path.expanduser("~/r2s_pokeflex/stage1")
OUT = S1 + "/out"; os.makedirs(OUT, exist_ok=True); sys.path.insert(0, PH)
from poke_real import load_take
from poke_obj import split_by_force
import drop_data as DD, drop_sim as DS
from drop_eval import DropProblem
from scipy.spatial.transform import Rotation as Rot
from scipy.stats import spearmanr

DEV = [1, 2, 3, 4, 5, 8]; FPS = 30.0; THR = 1.5; THR2 = 3.0
M = np.load(f"{PH}/takes/dice_mesh_u9.npz"); V, T, tri, H, RAD = M["V"], M["T"], M["tri"], M["H"].astype(float), float(M["RAD"])
DG = json.load(open(f"{S0}/out/data_diag.json"))
res = dict(note="units: mm, mm/s, ms, N, rad/s, m/s, mN m s; D > 0: the force record leads the pose record"); cur = {}
ring = lambda pts, xy, lo, hi: pts[(np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1]) >= lo) & (np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1]) < hi)]
p90 = lambda a: float(np.percentile(a[:, 2], 90)) if len(a) > 5 else np.nan


def crossing(t, y, thr, rising):
    """First time (linear interpolation) at which y crosses thr upward (rising) or downward, scanning forward."""
    for k in range(1, len(y)):
        if (rising and y[k - 1] < thr <= y[k]) or ((not rising) and y[k - 1] >= thr > y[k]):
            return t[k - 1] + (thr - y[k - 1]) / (y[k] - y[k - 1]) * (t[k] - t[k - 1])
    return np.nan


def lsq_sD(rows, use_out=True):
    A, b = [], []
    for r in rows:
        if np.isfinite(r["o_in"]) and np.isfinite(r["v_in"]):
            A.append([1.0, r["v_in"]]); b.append(r["o_in"])
        if use_out and np.isfinite(r["o_out"]) and np.isfinite(r["v_out"]):
            A.append([1.0, -r["v_out"]]); b.append(r["o_out"])
    A, b = np.array(A), np.array(b)
    if len(b) < 3:
        return dict(n=int(len(b)), s_mm=np.nan, D_ms=np.nan)
    x, *_ = np.linalg.lstsq(A, b, rcond=None); r_ = b - A @ x; cov = np.linalg.pinv(A.T @ A) * (r_ @ r_) / max(len(b) - 2, 1)
    return dict(n=int(len(b)), s_mm=float(x[0]), D_ms=1e3 * float(x[1]), se_s_mm=float(np.sqrt(cov[0, 0])), se_D_ms=1e3 * float(np.sqrt(cov[1, 1])),
                resid_rms_mm=float(np.sqrt(np.mean(r_**2))))


# ---------------------------------------------------------------------------------------------------- 1A.1
rows = []; takes = {}
for n in DEV:
    tk = load_take(f"{PH}/takes/FoamDice_T{n}.npz"); F = tk["F"]; tip = tk["tip"]; nf = len(F); t = np.arange(nf) / FPS
    pts = np.load(f"{PH}/takes/FoamDice_T{n}_frames.npz")["pts"].astype(float); top0 = float(np.percentile(pts[0][:, 2], 99.5))
    runs = split_by_force(F[:, 2]); trunc = DG["takes"][str(n)]["truncated_first"]; takes[n] = dict(tk=tk, runs=runs, trunc=trunc)
    for p, (i0, i1) in enumerate(runs):
        if p == 0 and trunc:
            continue
        pre = F[max(i0 - 3, 0):i0 + 2].mean(0)
        post_fr = [j for j in range(i1 + 1, min(i1 + 6, nf)) if tip[j, 2] > top0 + 0.005]
        post = F[post_fr].mean(0) if post_fr else pre
        fr = np.arange(i0, i1 + 1); w = (fr - i0) / max(i1 - i0, 1)
        Fz_pre = F[fr, 2] - pre[2]; Fz_lin = F[fr, 2] - ((1 - w) * pre[2] + w * post[2])
        z = tip[fr, 2]; kd = int(np.argmin(z)); kdi = i0 + kd; xy = tip[kdi, :2]
        s_rest = p90(ring(pts[i0], xy, 0.0, 0.015)); o = 1e3 * (z - s_rest)                 # tip height above the rest surface, mm
        vz = np.gradient(tip[:, 2]) * FPS * 1e3                                              # mm/s (negative going down)
        row = dict(take=n, poke=p + 1, i0=int(i0), i1=int(i1), kd=int(kdi), s_rest_mm=1e3 * s_rest, depth_mm=float(-o.min()))
        for tag, Fz, thr in (("", Fz_lin, THR), ("_prebase", Fz_pre, THR), ("_thr3", Fz_lin, THR2)):
            tl = t[fr]; L = np.arange(kd + 1); U = np.arange(kd, len(fr))
            ton = crossing(tl[L], Fz[L], thr, True); toff = crossing(tl[U], Fz[U], thr, False)
            o_in = float(np.interp(ton, tl, o)) if np.isfinite(ton) else np.nan; o_out = float(np.interp(toff, tl, o)) if np.isfinite(toff) else np.nan
            v_in = float(-np.interp(ton, t, vz)) if np.isfinite(ton) else np.nan; v_out = float(np.interp(toff, t, vz)) if np.isfinite(toff) else np.nan
            D = (o_in - o_out) / (v_in + v_out) if np.isfinite(o_in + o_out + v_in + v_out) and v_in + v_out > 1.0 else np.nan
            row.update({f"o_in{tag}": o_in, f"o_out{tag}": o_out, f"v_in{tag}": v_in, f"v_out{tag}": v_out, f"D_ms{tag}": 1e3 * D if np.isfinite(D) else np.nan,
                        f"s_mm{tag}": o_in - v_in * D if np.isfinite(D) else np.nan})
        # zero-force extrapolation of the 2-20 N band against tip height (check)
        for nm, idx in (("in", np.arange(kd + 1)), ("out", np.arange(kd, len(fr)))):
            m = (Fz_lin[idx] > 2) & (Fz_lin[idx] < 20)
            row[f"o_{nm}_extrap"] = float(-np.polyfit(o[idx][m], Fz_lin[idx][m], 1)[1] / np.polyfit(o[idx][m], Fz_lin[idx][m], 1)[0]) if m.sum() >= 2 else np.nan
        row["pre_minus_post_base_N"] = float(post[2] - pre[2])
        rows.append(row); cur[f"T{n}p{p + 1}_Fz"] = Fz_lin; cur[f"T{n}p{p + 1}_o"] = o
A1 = dict(rows=rows)
for tag in ("", "_prebase", "_thr3"):
    rr = [dict(o_in=r[f"o_in{tag}"], o_out=r[f"o_out{tag}"], v_in=r[f"v_in{tag}"], v_out=r[f"v_out{tag}"]) for r in rows]
    blk = dict(pooled=lsq_sD(rr), pooled_loading_only=lsq_sD(rr, use_out=False),
               per_take={n: lsq_sD([q for q, r in zip(rr, rows) if r["take"] == n]) for n in DEV},
               per_take_loading_only={n: lsq_sD([q for q, r in zip(rr, rows) if r["take"] == n], use_out=False) for n in DEV},
               per_poke_D_ms_median=float(np.nanmedian([r[f"D_ms{tag}"] for r in rows])),
               per_poke_D_ms_iqr=[float(np.nanpercentile([r[f"D_ms{tag}"] for r in rows], q)) for q in (25, 75)],
               per_poke_s_mm_median=float(np.nanmedian([r[f"s_mm{tag}"] for r in rows])),
               per_poke_s_mm_iqr=[float(np.nanpercentile([r[f"s_mm{tag}"] for r in rows], q)) for q in (25, 75)])
    # bootstrap over pokes
    rng = np.random.default_rng(0); bj, bl = [], []
    for _ in range(2000):
        pick = [rr[k] for k in rng.integers(0, len(rr), len(rr))]
        bj.append(lsq_sD(pick)["D_ms"]); bl.append(lsq_sD(pick, use_out=False)["D_ms"])
    blk["boot_ci95_D_ms_joint"] = [float(np.nanpercentile(bj, 2.5)), float(np.nanpercentile(bj, 97.5))]
    blk["boot_ci95_D_ms_loading"] = [float(np.nanpercentile(bl, 2.5)), float(np.nanpercentile(bl, 97.5))]
    A1["est" + (tag or "_main")] = blk
D_HAT_MS = A1["est_main"]["pooled"]["D_ms"]; A1["D_hat_ms"] = D_HAT_MS; A1["D_hat_frames"] = D_HAT_MS * FPS / 1e3
res["1A1"] = A1
print("1A.1 D_hat %.1f ms (%.2f frames), s %.2f mm; loading only D %.1f ms s %.2f mm" % (D_HAT_MS, D_HAT_MS * FPS / 1e3, A1["est_main"]["pooled"]["s_mm"],
      A1["est_main"]["pooled_loading_only"]["D_ms"], A1["est_main"]["pooled_loading_only"]["s_mm"]), flush=True)

# ---------------------------------------------------------------------------------------------------- 1A.2
ANC = f"{PH}/out/unified/anc_u9"; A2 = dict(source=ANC)
surfV = V[np.unique(tri)]
diag = {(r["take"], r["poke"]): r for r in DG["pokes"]}
shifts = dict(D0=0.0, Dhat=D_HAT_MS / 1e3, D2f=2.0 / FPS)
scale_rows = []
for n in DEV:
    Z = np.load(f"{ANC}/take_T{n}.npz"); Fs = Z["F"]; f0 = int(Z["f0"]); Xs = Z["Xs"].astype(float); tk = takes[n]["tk"]; Fm_all = tk["F"][:, 2]; nf = len(Fm_all)
    runs = takes[n]["runs"]; pn = list(range(1, len(runs) + 1))
    if takes[n]["trunc"]:
        runs = runs[1:]; pn = pn[1:]
    Vs0 = surfV - surfV.mean(0)
    for (i0, i1), p in zip(runs, pn):
        fr = np.arange(i0, i1 + 1); pre = tk["F"][max(i0 - 3, 0):i0 + 2, 2].mean()
        fs = Fs[fr - f0, 2]
        tilt = 0.0
        for i in fr:
            x = Xs[i - f0]; c = x.mean(0); U_, _, Vt_ = np.linalg.svd((x - c).T @ Vs0); R = U_ @ np.diag([1, 1, np.sign(np.linalg.det(U_ @ Vt_))]) @ Vt_
            tilt = max(tilt, float(np.degrees(np.arccos(np.clip(np.abs(R[2, :]).max(), -1, 1)))))
        row = dict(take=n, poke=int(p), tilt_max_deg=tilt, flipped=bool(tilt > 45.0))
        for nm, sh in shifts.items():
            fm = np.interp(fr - sh * FPS, np.arange(nf), Fm_all) - pre                     # measured force aligned with the pose: F(t - D)
            row[f"scale_{nm}"] = float((fm @ fs) / (fs @ fs))
        d = diag[(n, int(p))]
        row.update(depth_mm=d["depth_mm"], edge_mm=d["edge_dist_mm"], ecc_mm=d["ecc_mm"], speed_mm_s=d["load_speed_mm_s"], order=int(p))
        scale_rows.append(row)
A2["rows"] = scale_rows
keep = [r for r in scale_rows if not r["flipped"]]
for nm in shifts:
    y = np.array([r[f"scale_{nm}"] for r in keep]); out = dict(n=len(keep), median=float(np.median(y)), sd=float(np.std(y)))
    for v in ("depth_mm", "edge_mm", "ecc_mm", "speed_mm_s", "order"):
        xv = np.array([r[v] for r in keep]); rho, pv = spearmanr(xv, y); out[f"rho_{v}"] = [float(rho), float(pv)]
    X = np.c_[np.ones(len(keep)), [[r["depth_mm"], r["ecc_mm"], r["speed_mm_s"]] for r in keep]]; c, *_ = np.linalg.lstsq(X, y, rcond=None)
    out["lm_depth_ecc_speed"] = dict(coef=c.tolist(), R2=float(1 - np.var(y - X @ c) / np.var(y)), resid_sd=float(np.std(y - X @ c)))
    X2 = np.c_[np.ones(len(keep)), [[r["depth_mm"], r["ecc_mm"]] for r in keep]]; c2, *_ = np.linalg.lstsq(X2, y, rcond=None)
    out["lm_depth_ecc"] = dict(coef=c2.tolist(), R2=float(1 - np.var(y - X2 @ c2) / np.var(y)))
    A2[nm] = out
res["1A2"] = A2
print("1A.2", {nm: (A2[nm]["median"], A2[nm]["rho_speed_mm_s"]) for nm in shifts}, flush=True)

# ---------------------------------------------------------------------------------------------------- 1A.3
SUMM = json.load(open(f"{ANC}/summary.json"))
dz8 = DG["takes"]["8"]["fitted_low_point_mm"]; A3 = dict(correction_mm=dz8, fitted_low_point_all_dev_mm={n: DG["takes"][str(n)]["fitted_low_point_mm"] for n in DEV}, pokes=[])
for d in SUMM["takes"]["8"]["pokes"]:
    dd = diag[(8, d["poke"])]
    A3["pokes"].append(dict(poke=d["poke"], data_depth_mm=dd["depth_mm"], sim_depth_before_mm=d["top_rest"] - d["tip_z_min"],
                            sim_depth_after_mm=d["top_rest"] + dz8 - d["tip_z_min"], peak_meas_N=d["peak_meas"], peak_sim_before_N=d["peak_sim"]))
res["1A3"] = A3

# ---------------------------------------------------------------------------------------------------- 1A.4 and 1A.5
FL = np.load(f"{PH}/takes/drop_flight.npz")
dp = DropProblem(f"{PH}/takes/FoamDice_drops.npz", f"{PH}/takes/dice_mesh_u9.npz", f"{PH}/takes/drop_poses.npz", f"{PH}/takes/drop_flight.npz")
ds = DS.DropSim(V, T, 0.140, tri=tri); Ib = ds.inertia(); MASS = 0.140; G, K = dp.g_eff, dp.k; FPSD = 60.0


def support(R, t):
    d = R.T @ np.array([0, 0, -1.0]); q = np.sign(d) * (H - RAD) + RAD * d / np.linalg.norm(d); return R @ q + t


def windows(R, t, low, thr, nfit, start=0):
    n = len(t); j = start
    while j < n and low[j] > thr:
        j += 1
    a1 = j - 1; k = j
    while k < n and low[k] <= thr:
        k += 1
    b0 = k; e = b0
    while e + 1 < n and low[e + 1] > thr:
        e += 1
    a0 = max(start, a1 - nfit + 1) if nfit else start; b1 = min(e, b0 + nfit - 1) if nfit else min(e, b0 + 29)
    return a0, a1, b0, b1, j


def account(R, t, low, thr, nfit, j0, start=0):
    """Stage 0 accounting (s0_analyze.account, Iscale 1) plus the pre-impact state carried to frame j0 and the equivalent contact point."""
    a0, a1, b0, b1, jc = windows(R, t, low, thr, nfit, start)
    if a1 - a0 < 2 or b1 - b0 < 3:
        return None
    fpre = DD.fit_flights([t[a0:a1 + 1]], g_eff=G, k=K); s = fpre["states"][0]; pos, vel = DD.flight(s[:3], s[3:], G, K, max(a1, j0) - a0 + 1); v_a = vel[a1 - a0]
    fpost = DD.fit_flights([t[b0:b1 + 1]], g_eff=G, k=K); v_b = fpost["states"][0][3:]
    Ra, w_a = DropProblem._spin_fit(R[a0:a1 + 1]); Rb, w_b = DropProblem._spin_fit(R[b0:b1 + 1])
    Rb0 = Rot.from_rotvec(-w_b * (b1 - b0) / FPSD).as_matrix() @ Rb
    dtw = (b0 - a1) / FPSD; drag = MASS * K * 0.5 * (np.linalg.norm(v_a) * v_a + np.linalg.norm(v_b) * v_b) * dtw
    Jc = MASS * (v_b - v_a) + MASS * np.array([0, 0, G]) * dtw + drag
    dL = Rb0 @ Ib @ Rb0.T @ w_b - Ra @ Ib @ Ra.T @ w_a
    rg = support(Ra, t[a1]) - t[a1]; h = float(-rg[2])
    y = (dL[0] - h * Jc[1]) / Jc[2]; x = -(dL[1] + h * Jc[0]) / Jc[2]; resid = dL[2] - (x * Jc[1] - y * Jc[0])
    out = dict(win=[int(a0), int(a1), int(b0), int(b1)], v_a=v_a, w_a=w_a, v_b=v_b, w_b=w_b, J=Jc, dL=dL, h=h, rc=np.array([x, y]), rc_abs=float(np.hypot(x, y)),
               resid_z=float(resid), tn_ratio=float(np.hypot(Jc[0], Jc[1]) / Jc[2]), r_geo_h=rg[:2])
    if j0 >= a0:
        out["c_j0"] = pos[j0 - a0]; out["v_j0"] = vel[j0 - a0]
    else:                                                                                            # window starts after j0: integrate back
        pb, vb_ = DD.flight(s[:3], s[3:], G, K, a0 - j0 + 1, fps=-FPSD); out["c_j0"] = pb[-1]; out["v_j0"] = vb_[-1]
    return out


VAR = [(thr, nf) for thr in (0.02, 0.03, 0.04) for nf in (8, 5)]


def summ(acc):
    good = [a for a in acc if a is not None]; o = dict(n=len(good))
    for k in ("v_a", "w_a", "v_b", "w_b", "J", "dL", "rc", "c_j0", "v_j0", "r_geo_h"):
        vals = [a[k] for a in good if k in a]
        if vals:
            o[k] = dict(med=np.median(vals, 0).tolist(), lo=np.min(vals, 0).tolist(), hi=np.max(vals, 0).tolist())
    for k in ("h", "rc_abs", "resid_z", "tn_ratio"):
        vals = [a[k] for a in good]; o[k] = [float(np.median(vals)), float(np.min(vals)), float(np.max(vals))]
    o["wb_abs"] = [float(np.median([np.linalg.norm(a["w_b"]) for a in good])), float(min(np.linalg.norm(a["w_b"]) for a in good)), float(max(np.linalg.norm(a["w_b"]) for a in good))]
    o["vh_b"] = [float(np.median([np.hypot(*a["v_b"][:2]) for a in good])), float(min(np.hypot(*a["v_b"][:2]) for a in good)), float(max(np.hypot(*a["v_b"][:2]) for a in good))]
    return o


A4, A5 = {}, {}
for i in range(3):
    st = dp.start[i]; j0 = st["j0"]; zf = st["zf"]; Pz = dp.poses[i]; R_d, t_d = Pz["R"], Pz["t"]; low_d = DD.low_point(R_d, t_d, H, RAD) - zf
    st0 = [int(m_[1]) for m_ in FL["meta"] if int(m_[0]) == i][0]
    dat = summ([account(R_d, t_d, low_d, thr, nf, j0, start=st0) for thr, nf in VAR])
    sim_start = dict(c=np.asarray(st["c"]).tolist(), v=np.asarray(st["v"]).tolist(), w=np.asarray(st["w"]).tolist(), j0=int(j0))
    dv = np.array(dat["v_j0"]["med"]) - st["v"]; dw = np.array(dat["w_a"]["med"]) - st["w"]
    half_v = 0.5 * (np.array(dat["v_j0"]["hi"]) - np.array(dat["v_j0"]["lo"])); half_w = 0.5 * (np.array(dat["w_a"]["hi"]) - np.array(dat["w_a"]["lo"]))
    incons_v = bool(np.any(np.abs(dv) > np.maximum(half_v, 0.05))); incons_w = bool(np.any(np.abs(dw) > np.maximum(half_w, 0.3)))
    A4[i] = dict(data_windows=dat, sim_start=sim_start, dv=dv.tolist(), dw=dw.tolist(), window_half_range_v=half_v.tolist(), window_half_range_w=half_w.tolist(),
                 inconsistent_v=incons_v, inconsistent_w=incons_w, rule="inconsistent when a component differs by more than max(window half-range, 0.05 m/s | 0.3 rad/s)",
                 new_start=dict(c=dat["c_j0"]["med"], v=dat["v_j0"]["med"], w=dat["w_a"]["med"]) if (incons_v or incons_w) else None)
    A5[i] = dict(data=dict(rc_mm=(1e3 * np.array(dat["rc"]["med"])).tolist(), rc_lo_mm=(1e3 * np.array(dat["rc"]["lo"])).tolist(), rc_hi_mm=(1e3 * np.array(dat["rc"]["hi"])).tolist(),
                           rc_abs_mm=[1e3 * x for x in dat["rc_abs"]], resid_z_mNms=[1e3 * x for x in dat["resid_z"]], tn_ratio=dat["tn_ratio"], h_mm=[1e3 * x for x in dat["h"]],
                           J=dat["J"]["med"], dL_mNms=(1e3 * np.array(dat["dL"]["med"])).tolist(), wb_abs=dat["wb_abs"], vh_b=dat["vh_b"], v_b=dat["v_b"]["med"], w_b=dat["w_b"]["med"]))
    for tag in ("s1", "p0+1", "p0-1", "p1+1", "p1-1"):
        Z = np.load(f"{S0}/out/drop{i}_{tag}.npz"); Rs, cs = Z["R"], Z["c"]
        Rcat = np.concatenate([R_d[:j0], Rs]); tcat = np.concatenate([t_d[:j0], cs]); lowc = DD.low_point(Rcat, tcat, H, RAD) - zf
        sm = summ([account(Rcat, tcat, lowc, thr, nf, j0, start=st0) for thr, nf in VAR])
        blk = dict(rc_mm=(1e3 * np.array(sm["rc"]["med"])).tolist(), rc_abs_mm=[1e3 * x for x in sm["rc_abs"]], resid_z_mNms=[1e3 * x for x in sm["resid_z"]],
                   tn_ratio=sm["tn_ratio"], h_mm=[1e3 * x for x in sm["h"]], J=sm["J"]["med"], dL_mNms=(1e3 * np.array(sm["dL"]["med"])).tolist(),
                   wb_abs=sm["wb_abs"], vh_b=sm["vh_b"], v_b=sm["v_b"]["med"], w_b=sm["w_b"]["med"])
        blk["gap_to_data_mm"] = float(np.hypot(*(np.array(blk["rc_mm"]) - np.array(A5[i]["data"]["rc_mm"]))))
        if tag == "s1":
            rc = Z["rec"]; dt = float(Z["dt"]); Mtot = float(Z["M"]); c_st = rc[:, 9:12] / Mtot; on = np.where(rc[:, 0] > 0)[0]
            gaps = np.where(np.diff(on) * dt > 0.005)[0]; ep = on[: (gaps[0] + 1 if len(gaps) else len(on))]; sl = slice(ep[0], ep[-1] + 1)
            Jn = rc[sl, 0]; Jt = rc[sl, 1:3]; Sx = rc[sl, 3:6]; Lt = rc[sl, 6:9]; cc = c_st[sl]
            Ln = np.cross(Sx - cc * Jn[:, None], np.array([0, 0, 1.0])).sum(0); Ltc = (Lt - np.cross(cc, np.c_[Jt, np.zeros(len(Jt))])).sum(0)
            ncen = (Sx.sum(0) / Jn.sum()) - cc[len(cc) // 2]
            P = np.r_[Jt.sum(0), Jn.sum()]; L = Ln + Ltc; h = -float(ncen[2])
            y = (L[0] - h * P[1]) / P[2]; x = -(L[1] + h * P[0]) / P[2]
            blk["hooks"] = dict(P=P.tolist(), L_normal_mNms=(1e3 * Ln).tolist(), L_tangential_mNms=(1e3 * Ltc).tolist(), normal_centroid_rel_com_mm=(1e3 * ncen).tolist(),
                                rc_from_hooks_at_contact_height_mm=[1e3 * x, 1e3 * y], tn_ratio=float(np.hypot(*P[:2]) / P[2]), episode=[int(ep[0]), int(ep[-1])])
            A5[i]["sim_s1"] = blk
        else:
            A5[i].setdefault("sim_pose", {})[tag] = blk
    if i == 1:
        A4[i]["D2_pose_sensitivity_vh"] = {tag: dict(vh_vec=A5[i]["sim_pose"][tag]["v_b"][:2], vh=A5[i]["sim_pose"][tag]["vh_b"][0]) for tag in ("p0+1", "p0-1", "p1+1", "p1-1")}
        A4[i]["D2_pose_sensitivity_vh"]["s1"] = dict(vh_vec=A5[i]["sim_s1"]["v_b"][:2], vh=A5[i]["sim_s1"]["vh_b"][0])
        A4[i]["D2_pose_sensitivity_vh"]["data"] = dict(vh_vec=A5[i]["data"]["v_b"][:2], vh=A5[i]["data"]["vh_b"][0])
res["1A4"] = A4; res["1A5"] = A5
json.dump(res, open(f"{OUT}/data1a.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))
np.savez_compressed(f"{OUT}/data1a.npz", **{k: np.asarray(v, float) for k, v in cur.items()})
for i in range(3):
    print("drop %d: inconsistent v %s w %s | rc data %s sim %s gap %.1f mm | Pt/Pn data %.3f sim %.3f" % (
        i + 1, A4[i]["inconsistent_v"], A4[i]["inconsistent_w"], np.round(A5[i]["data"]["rc_mm"], 1), np.round(A5[i]["sim_s1"]["rc_mm"], 1), A5[i]["sim_s1"]["gap_to_data_mm"],
        A5[i]["data"]["tn_ratio"][0], A5[i]["sim_s1"]["tn_ratio"][0]))
print("1A done")
