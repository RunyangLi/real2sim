"""Stage 2 analysis (CPU). Products in ~/r2s_pokeflex/stage2/out.
    python s2_an.py conv        2A.1-2A.3: poke metrics of the calibration and convergence runs, Richardson per zeta family, choice of mesh and zeta
                                -> an2a.json, choice2a.json
    python s2_an.py block       2A.4 summary (reads block2a4.json, adds the stage 1 dice numbers)
    python s2_an.py d2tilt      2A.5(b) rerun: D2 post-impact state, tilted against level floor -> an_d2tilt.json
    python s2_an.py drops       2B -> an2b.json, an2b_curves.json
    python s2_an.py foam        2C.3 -> an2c.json, an2c_curves.json
    python s2_an.py foamdrop    2C.4 -> an2c4.json
Measured force aligned to the pose record with D in {0, D_hat, 2 frames}: F_al(t) = F_raw(t - D) (D > 0: the force record leads).
Depth = data rest-surface height at the deepest tip position (90th percentile of the points within 15 mm) minus tip height (stage 1 definition).
"""
import os, sys, json, numpy as np
PH = os.path.expanduser("~/r2s_pokeflex/phys"); S1 = os.path.expanduser("~/r2s_pokeflex/stage1"); S2 = os.path.expanduser("~/r2s_pokeflex/stage2"); OUT = S2 + "/out"
sys.path.insert(0, PH)
from poke_real import load_take
from scipy.optimize import brentq

FPS = 30.0; THR = 1.5; SIG = 0.0027; NPT = 3000
DHAT = json.load(open(f"{S1}/out/data1a.json"))["1A1"]["D_hat_ms"] / 1e3
SHIFTS = {"D0": 0.0, "Dhat": DHAT, "D2f": 2.0 / FPS}
HMM = {"u9": 9.0, "r45": 4.5, "r30": 3.0}
edges = np.arange(0.0, 0.1001, 0.005); m5080 = (edges[:-1] >= 0.05) & (edges[1:] <= 0.08)
mode = sys.argv[1]


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


def ringstats(P, xy):
    r = np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]); out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (r >= lo) & (r < hi) & (P[:, 2] > 0.06)
        out.append((np.median(P[m, 2]), np.percentile(P[m, 2], 90), m.sum()) if m.sum() >= 5 else (np.nan, np.nan, m.sum()))
    return np.array(out)


def observe_mesh(V, tri):
    rng = np.random.default_rng(0); A_ = 0.5 * np.linalg.norm(np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]]), axis=1)
    TS = rng.choice(len(tri), NPT, p=A_ / A_.sum()); U2 = rng.random((NPT, 2)); U2[U2.sum(1) > 1] = 1 - U2[U2.sum(1) > 1]; BW = np.c_[1 - U2.sum(1), U2]

    def f(X, k):
        p = BW[:, :1] * X[tri[TS, 0]] + BW[:, 1:2] * X[tri[TS, 1]] + BW[:, 2:] * X[tri[TS, 2]]
        return p + np.random.default_rng(1000 + k).normal(0, SIG, p.shape)
    return f


def crossing_down(x, y, thr):
    for k in range(1, len(y)):
        if y[k - 1] >= thr > y[k]:
            return x[k - 1] + (thr - y[k - 1]) / (y[k] - y[k - 1]) * (x[k] - x[k - 1])
    return np.nan


def slope_ratio(dep, F):
    m = F > 2.0; d, f = dep[m], F[m]
    if len(d) < 4:
        return np.nan
    mid = 0.5 * (d.min() + d.max()); a = d <= mid; b = d > mid
    if a.sum() < 2 or b.sum() < 2:
        k = len(d) // 2; a = np.arange(len(d)) < k; b = ~a
    s1 = np.polyfit(d[a], f[a], 1)[0]; s2 = np.polyfit(d[b], f[b], 1)[0]
    return float(s2 / s1) if s1 > 0 else np.nan


def stretches(V, T, X, sel):
    Dm = np.transpose(V[T[sel, 1:]] - V[T[sel, :1]], (0, 2, 1)); Ds = np.transpose(X[T[sel, 1:]] - X[T[sel, :1]], (0, 2, 1))
    Fm = Ds @ np.linalg.inv(Dm); C = np.transpose(Fm, (0, 2, 1)) @ Fm; lam = np.sqrt(np.clip(np.linalg.eigvalsh(C), 0, None)); J = np.linalg.det(Fm)
    vol = np.linalg.det(Dm) / 6.0; lam[:, 0] *= np.sign(J)
    return lam, J, vol


TK = {}
PEN = None
if mode in ("conv", "foam"):
    sys.path[:0] = [os.path.expanduser("~/r2s_pokeflex/stage1"), S2]
    import unified_sim as US, s2_var as S2V

    def PEN(V, T, tri):
        sm = US.UniSim(V, T, 0.140, device="cpu", tri=tri); return sm.masses(), S2V.node_area_all(sm)


def take(n):
    if n not in TK:
        tk = load_take(f"{PH}/takes/FoamDice_T{n}.npz"); pts = np.load(f"{PH}/takes/FoamDice_T{n}_frames.npz")["pts"].astype(float); TK[n] = (tk, pts)
    return TK[n]


def poke_metrics(fn, n=1, scale=False, curves=None, cname=None):
    """Stage 1B metrics of one T1 poke 3 run; scale=True: the simulated force is multiplied by c = measured peak (D_hat) / simulated peak first."""
    tk, pts = take(n); Fraw = tk["F"][:, 2]; nf_all = len(Fraw)
    Z = np.load(fn); f0 = int(Z["f0"]); i0, i1 = int(Z["i0"]), int(Z["i1"]); w0, w1 = map(int, Z["win"])
    V, T, tri = Z["V"], Z["T"], Z["tri"]; vol0 = np.linalg.det(V[T[:, 1:]] - V[T[:, :1]]) / 6.0
    fr = np.arange(i0, i1 + 1); tips = Z["tips"]; axes = Z["axes"]; z = tips[fr - f0, 2]; kd = int(np.argmin(z)); kdi = i0 + kd
    xy = tips[kdi - f0, :2]; rr = np.hypot(pts[i0][:, 0] - xy[0], pts[i0][:, 1] - xy[1]); s_rest = np.percentile(pts[i0][rr < 0.015, 2], 90)
    dep = 1e3 * (s_rest - z); pre = tk["F"][max(i0 - 3, 0):i0 + 2, 2].mean()
    Fs0 = Z["F"][fr - f0, 2]; Fm_hat = np.interp(fr - DHAT * FPS, np.arange(nf_all), Fraw) - pre
    c = float(Fm_hat.max() / Fs0.max()); Fs = c * Fs0 if scale else Fs0
    out = dict(level_mm=HMM.get(str(fn).split("_")[-2], None), frames=[i0, i1, kdi], depth_max_mm=float(dep.max()), peak_sim_N=float(Fs0.max()), peak_meas_Dhat_N=float(Fm_hat.max()),
               scale_c=c, dt=float(Z["dt"]), sub=int(Z["sub"]), nodes=int(len(V)), tets=int(len(T)), sub_w_max=float(Z["sub_w"].max()), sub_needed_max=int(Z["sub_needed_max"]),
               sub_cap=int(Z["sub_cap"]), kt_max_over_2mu=float(Z["kt_frames"].max()) / (2 * 28909.2) if Z["kt_frames"].max() > 0 else None)
    L = np.arange(len(fr)) <= kd
    for nm, sh in SHIFTS.items():
        Fm = np.interp(fr - sh * FPS, np.arange(nf_all), Fraw) - pre
        out[nm] = dict(peak_meas_N=float(Fm.max()), peak_ratio=float(Fs0.max() / Fm.max()), rms_load_N=float(np.sqrt(np.mean((Fs - Fm)[L] ** 2))),
                       rms_unload_N=float(np.sqrt(np.mean((Fs - Fm)[~L] ** 2))), slope_ratio_meas=slope_ratio(dep[L], Fm[L]), slope_ratio_sim=slope_ratio(dep[L], Fs0[L]),
                       sep_depth_meas_mm=float(crossing_down(dep[kd:], Fm[kd:], THR)), sep_depth_sim_mm=float(crossing_down(dep[kd:], Fs[kd:], THR)))
        out[nm]["slope_ratio_diff"] = out[nm]["slope_ratio_sim"] - out[nm]["slope_ratio_meas"]
        out[nm]["sep_depth_diff_mm"] = out[nm]["sep_depth_sim_mm"] - out[nm]["sep_depth_meas_mm"]
        if curves is not None:
            curves[f"Fmeas_{nm}"] = Fm
    JF = Z["JF"]; jrun = Z["jrun"]; invvol = np.array([vol0[JF[k] < 0].sum() for k in range(len(JF))])
    rec = Z["rec"]; recf = Z["recf"]; kpk = int(np.argmax(Fs0))
    out.update(jmin_substep=float(jrun.min()), jmin_frame_min=float(JF.min()), frames_with_inversion=int((invvol > 0).sum()), inv_vol_max_ml=1e6 * float(invvol.max()),
               tets_inverted_ever=int((jrun < 0).sum()), end_pen_max_mm=1e3 * float(rec[:, 15].max()), end_pen_at_peak_mm=1e3 * float(rec[kpk, 15]),
               end_pen_last_frame_mm=1e3 * float(rec[kd:, 15][rec[kd:, 12] > 0][-1]) if (rec[kd:, 12] > 0).any() else 0.0,
               side_pen_max_mm=1e3 * float(rec[:, 16].max()), floor_pen_max_mm=1e3 * float(recf[:, 1].max()),
               side_share_axial_at_peak=float(rec[kpk, 8] / max(rec[kpk, 2] + rec[kpk, 5] + rec[kpk, 8], 1e-12)))
    if PEN is not None:
        mn, An = PEN(V, T, tri); Xp = Z["Xw"][kpk].astype(float); tpp = tips[i0 + kpk - f0]; axp = axes[i0 + kpk - f0]; q = Xp - tpp; hh = q @ axp
        dd = np.linalg.norm(q - np.outer(hh, axp), axis=1); ins = (hh > 0) & (hh < 0.19) & (dd < 0.01); pr = 0.01 - dd; endn = ins & ~((pr < hh) & (dd > 1e-9))
        wgt = (mn if "prod" in str(fn) else An)[endn] * hh[endn]
        out["end_pen_fw_at_peak_mm"] = 1e3 * float((hh[endn] * wgt).sum() / max(wgt.sum(), 1e-30)); out["end_nodes_at_peak"] = int(endn.sum()); out["side_nodes_at_peak"] = int((ins & ~endn).sum())
    obs = observe_mesh(V, tri); X = Z["Xw"][kdi - f0 - w0].astype(float)
    pd = ringstats(pts[kdi], xy); ps = ringstats(obs(X, kdi), xy); dprof = ps[:, :2] - pd[:, :2]
    out["profile_5080_median_mm"] = float(1e3 * np.nanmedian(dprof[m5080, 0])); out["profile_5080_p90_mm"] = float(1e3 * np.nanpercentile(np.abs(dprof[m5080, 0]), 90))
    out["profile_5080_mean_mm"] = float(1e3 * np.nanmean(dprof[m5080, 0])); out["profile_5080_p90ring_mean_mm"] = float(1e3 * np.nanmean(dprof[m5080, 1]))
    tp = tips[kdi - f0]; ax = axes[kdi - f0]; cc = X[T].mean(1); h = (cc - tp) @ ax; rad = np.linalg.norm((cc - tp) - np.outer(h, ax), axis=1)
    for tag, rmax in (("under_stick_r10", 0.010), ("under_end_face_r15", 0.015)):
        sel = (rad <= rmax) & (h <= 0.0) & (h >= -0.010)
        if sel.any():
            lam, J, vv = stretches(V, T, X, sel)
            out[tag] = dict(n_tets=int(sel.sum()), volume_ratio=float((J * vv).sum() / vv.sum()), J_median=float(np.median(J)), J_min=float(J.min()),
                            lam_min=float(lam[:, 0].min()), lam_min_p10=float(np.percentile(lam[:, 0], 10)), lam_min_median=float(np.median(lam[:, 0])),
                            lam_max_median=float(np.median(lam[:, 2])))
    if curves is not None:
        curves.update(dep=dep, Fs=Fs, Fs_raw=Fs0, prof_sim=ps[:, :2], prof_data=pd[:, :2], invvol_ml=1e6 * invvol, jmin_fr=JF.min(1), dt_frames=Z["dt_frames"][fr - f0],
                      kt=Z["kt_frames"][fr - f0])
    return out


def richardson(h, f):
    h = np.asarray(h, float); f = np.asarray(f, float); r12, r23 = f[0] - f[1], f[1] - f[2]; o = dict(h_mm=h.tolist(), peak_N=f.tolist(), monotone=bool(r12 * r23 > 0))
    g = lambda p: r12 * (h[1] ** p - h[2] ** p) - r23 * (h[0] ** p - h[1] ** p)
    try:
        p = brentq(g, 0.05, 8.0); C = r23 / (h[1] ** p - h[2] ** p); fx = f[2] - C * h[2] ** p; gci = 1.25 * abs(r23) / ((h[1] / h[2]) ** p - 1.0)
        o.update(order=float(p), extrapolated_N=float(fx), gci_fine_N=float(gci), band_N=[float(fx - gci), float(fx + gci)])
    except Exception as e:
        o.update(order=None, extrapolated_N=None, note="no root for the observed order in [0.05, 8]" + ("; non-monotone" if r12 * r23 <= 0 else ""))
    o["rel_3_vs_45"] = float(abs(r23) / f[1]); o["rel_45_vs_9"] = float(abs(r12) / f[0])
    o["converged_rule"] = bool(abs(r23) / f[1] <= 0.03 and abs(r23) <= abs(r12))
    return o


# ------------------------------------------------------------------------------------------------------------------------------------ 2A
if mode == "conv":
    res = dict(D_hat_ms=1e3 * DHAT); cur = {}
    cal = json.load(open(f"{OUT}/cal2a1.json")); res["cal"] = cal
    for tag in ["cal_u9_prod", cal["case"]] + [f"conv_{lev}_z{z}" for z in (0, 2) for lev in ("u9", "r45", "r30")]:
        fn = f"{OUT}/{tag}.npz"
        if not os.path.exists(fn):
            continue
        cv = {}; res[tag] = poke_metrics(fn, curves=cv); cur[tag] = cv
        o = res[tag]; print(tag, "peak %.2f N pen %.2f mm (fw at peak %.2f) slope %.2f sep %.1f mm prof %.1f mm jmin %.3f inv %.2f ml dt %.2e" % (
            o["peak_sim_N"], o["end_pen_max_mm"], o.get("end_pen_fw_at_peak_mm", np.nan), o["Dhat"]["slope_ratio_sim"], o["Dhat"]["sep_depth_sim_mm"], o["profile_5080_median_mm"],
            o["jmin_substep"], o["inv_vol_max_ml"], o["dt"]), flush=True)
    fam = {}
    for z in (0, 2):
        tags = [f"conv_{lev}_z{z}" for lev in ("u9", "r45", "r30")]
        if all(t in res for t in tags):
            fam[z] = richardson([9.0, 4.5, 3.0], [res[t]["peak_sim_N"] for t in tags]); res[f"richardson_z{z}"] = fam[z]; print("richardson z", z, fam[z], flush=True)
    # damping and inversion (pre-registered: zeta 0.2 substep min J > 0.05 and peak change <= 3 % -> chatter, adopt zeta 0.2)
    dmp = {}
    for lev in ("u9", "r45", "r30"):
        a, b = res.get(f"conv_{lev}_z0"), res.get(f"conv_{lev}_z2")
        if a and b:
            dmp[lev] = dict(peak_change=float((b["peak_sim_N"] - a["peak_sim_N"]) / a["peak_sim_N"]), jmin_z0=a["jmin_substep"], jmin_z2=b["jmin_substep"],
                            inv_ml_z0=a["inv_vol_max_ml"], inv_ml_z2=b["inv_vol_max_ml"], pen_z0=a["end_pen_max_mm"], pen_z2=b["end_pen_max_mm"])
    res["damping"] = dmp
    chatter = bool(dmp) and all(d["jmin_z2"] > 0.05 and abs(d["peak_change"]) <= 0.03 for d in dmp.values())
    zeta = 0.2 if chatter else 0.0; zf = 2 if chatter else 0
    tags = [f"conv_{lev}_z{zf}" for lev in ("u9", "r45", "r30")]
    level = "r45"; note = "no level within 3 % of the 3 mm peak: 4.5 mm by rule"
    if all(t in res for t in tags):
        p3 = res[tags[2]]["peak_sim_N"]
        for lev, t in zip(("u9", "r45", "r30"), tags):
            if abs(res[t]["peak_sim_N"] - p3) / p3 <= 0.03:
                level = lev; note = f"coarsest level with the peak within 3 % of the 3 mm peak ({100 * (res[t]['peak_sim_N'] - p3) / p3:+.1f} %)"; break
    if level == "r30":
        level, note = "r45", "only the 3 mm level itself qualifies: 4.5 mm by rule"
    choice = dict(kA=cal["kA"], zeta=zeta, level=level, chatter_rule=chatter, note=note)
    jdump(choice, f"{OUT}/choice2a.json"); res["choice"] = choice; print("choice", choice, flush=True)
    jdump(res, f"{OUT}/an2a.json")
    jdump({t: {k: (np.asarray(v).tolist()) for k, v in cv.items()} for t, cv in cur.items()}, f"{OUT}/an2a_curves.json")

# ------------------------------------------------------------------------------------------------------------------------------------ 2C
elif mode == "foam":
    ch = json.load(open(f"{OUT}/choice2a.json")); res = dict(choice=ch, D_hat_ms=1e3 * DHAT); cur = {}
    for nm in ("nh_g3", "nh_g0", "hf2_g3", "hf2_g0", "hf8_g3", "hf8_g0"):
        fn = f"{OUT}/foam_{nm}.npz"
        if not os.path.exists(fn):
            continue
        cv = {}; o = poke_metrics(fn, scale=True, curves=cv); o["mu0_times_c_kPa"] = 28.9092 * o["scale_c"]; res[nm] = o; cur[nm] = cv
        print(nm, "c %.3f mu0c %.1f kPa | prof med %.1f p90 %.1f mm | slope diff %.2f %.2f %.2f | sep diff %.1f mm | rms L %.2f U %.2f N | jmin %.3f inv %.2f ml | vr %.2f lam %.2f" % (
            o["scale_c"], o["mu0_times_c_kPa"], o["profile_5080_median_mm"], o["profile_5080_p90_mm"], o["D0"]["slope_ratio_diff"], o["Dhat"]["slope_ratio_diff"], o["D2f"]["slope_ratio_diff"],
            o["Dhat"]["sep_depth_diff_mm"], o["Dhat"]["rms_load_N"], o["Dhat"]["rms_unload_N"], o["jmin_substep"], o["inv_vol_max_ml"],
            o.get("under_stick_r10", {}).get("volume_ratio", np.nan), o.get("under_stick_r10", {}).get("lam_min", np.nan)), flush=True)
    jdump(res, f"{OUT}/an2c.json")
    jdump({t: {k: (np.asarray(v).tolist()) for k, v in cv.items()} for t, cv in cur.items()}, f"{OUT}/an2c_curves.json")

# ------------------------------------------------------------------------------------------------------------------------------------ drops
elif mode in ("drops", "foamdrop", "d2tilt"):
    import drop_data as DD, drop_sim as DS
    from drop_eval import DropProblem
    from scipy.spatial.transform import Rotation as Rot
    M9 = np.load(f"{PH}/takes/dice_mesh_u9.npz"); H, RAD = M9["H"].astype(float), float(M9["RAD"])
    dp = DropProblem(f"{PH}/takes/FoamDice_drops.npz", f"{PH}/takes/dice_mesh_u9.npz", f"{PH}/takes/drop_poses.npz", f"{PH}/takes/drop_flight.npz")
    FL = np.load(f"{PH}/takes/drop_flight.npz"); G, K = dp.g_eff, dp.k; FPSD = 60.0; MASS = 0.140
    A5 = json.load(open(f"{S1}/out/data1a.json"))["1A5"]
    VAR = [(thr, nf) for thr in (0.02, 0.03, 0.04) for nf in (8, 5)]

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

    def account(R, t, low, thr, nfit, Ib, start=0):
        a0, a1, b0, b1, jc = windows(R, t, low, thr, nfit, start)
        if a1 - a0 < 2 or b1 - b0 < 3:
            return None
        fpre = DD.fit_flights([t[a0:a1 + 1]], g_eff=G, k=K); s = fpre["states"][0]; _, vel = DD.flight(s[:3], s[3:], G, K, a1 - a0 + 1); v_a = vel[-1]
        fpost = DD.fit_flights([t[b0:b1 + 1]], g_eff=G, k=K); v_b = fpost["states"][0][3:]
        Ra, w_a = DropProblem._spin_fit(R[a0:a1 + 1]); Rb, w_b = DropProblem._spin_fit(R[b0:b1 + 1])
        Rb0 = Rot.from_rotvec(-w_b * (b1 - b0) / FPSD).as_matrix() @ Rb
        dtw = (b0 - a1) / FPSD; drag = MASS * K * 0.5 * (np.linalg.norm(v_a) * v_a + np.linalg.norm(v_b) * v_b) * dtw
        Jc = MASS * (v_b - v_a) + MASS * np.array([0, 0, G]) * dtw + drag
        dL = Rb0 @ Ib @ Rb0.T @ w_b - Ra @ Ib @ Ra.T @ w_a
        rg = support(Ra, t[a1]) - t[a1]; h = float(-rg[2])
        y = (dL[0] - h * Jc[1]) / Jc[2]; x = -(dL[1] + h * Jc[0]) / Jc[2]; resid = dL[2] - (x * Jc[1] - y * Jc[0])
        return dict(v_b=v_b, w_b=w_b, J=Jc, dL=dL, h=h, rc=np.array([x, y]), resid_z=float(resid), tn=float(np.hypot(Jc[0], Jc[1]) / Jc[2]))

    def med(acc, k):
        return np.median([a[k] for a in acc if a is not None], 0)

    def post_state(i, Rs, cs, Ib):
        st = dp.start[i]; j0 = st["j0"]; Pz = dp.poses[i]; R_d, t_d = Pz["R"], Pz["t"]; st0 = [int(m_[1]) for m_ in FL["meta"] if int(m_[0]) == i][0]
        Rcat = np.concatenate([R_d[:j0], Rs]); tcat = np.concatenate([t_d[:j0], cs]); low = DD.low_point(Rcat, tcat, H, RAD) - st["zf"]
        good = [a for a in (account(Rcat, tcat, low, thr, nf, Ib, start=st0) for thr, nf in VAR) if a is not None]
        rc_data = np.array(A5[str(i)]["data"]["rc_mm"]); w_data = A5[str(i)]["data"]["wb_abs"][0]
        w_b = med(good, "w_b"); v_b = med(good, "v_b"); J = med(good, "J"); dL = med(good, "dL"); rc = 1e3 * med(good, "rc")
        wabs = float(np.median([np.linalg.norm(a["w_b"]) for a in good])); vh = float(np.median([np.hypot(*a["v_b"][:2]) for a in good]))
        return dict(w_b=w_b.tolist(), wb_abs=wabs, wb_abs_range=[float(min(np.linalg.norm(a["w_b"]) for a in good)), float(max(np.linalg.norm(a["w_b"]) for a in good))],
                    v_b=v_b.tolist(), vh_b=vh, vh_vec=v_b[:2].tolist(), vz_b=float(v_b[2]), J=J.tolist(), dL_mNms=(1e3 * dL).tolist(), dLz_mNms=1e3 * float(dL[2]), rc_mm=rc.tolist(),
                    gap_to_data_mm=float(np.hypot(*(rc - rc_data))), tn_ratio=float(np.median([a["tn"] for a in good])),
                    resid_z_mNms=1e3 * float(np.median([a["resid_z"] for a in good])), wb_ratio_to_data=wabs / w_data)

    def data_block(i):
        d = A5[str(i)]["data"]
        return dict(rc_mm=d["rc_mm"], wb_abs=d["wb_abs"][0], wb_range=d["wb_abs"][1:], vh_b=d["vh_b"][0], v_b=d["v_b"], w_b=d["w_b"], J=d["J"], tn_ratio=d["tn_ratio"][0],
                    dL_mNms=d["dL_mNms"])

    def hooks(Z, out, cur, cname):
        rec = Z["rec"]; Mt = float(Z["M"]); c_st = rec[:, 9:12] / Mt; on = np.where(rec[:, 0] > 0)[0]
        dts = Z["dts"] if "dts" in Z.files else np.full(len(rec), float(Z["dt"]))
        tt = np.cumsum(dts) - dts[0]
        gaps = np.where(np.diff(tt[on]) > 0.005)[0]; ep = on[: (gaps[0] + 1 if len(gaps) else len(on))]; e0, e1 = int(ep[0]), int(ep[-1])
        sl = slice(e0, e1 + 1); Jn = rec[sl, 0]; Jt = rec[sl, 1:3]; Sx = rec[sl, 3:6]; Lt = rec[sl, 6:9]; cc = c_st[sl]
        Ln = np.cross(Sx - cc * Jn[:, None], np.array([0, 0, 1.0])).sum(0); Ltc = (Lt - np.cross(cc, np.c_[Jt, np.zeros(len(Jt))])).sum(0)
        ncen = (Sx.sum(0) / Jn.sum()) - cc[len(cc) // 2]; cumJ = np.cumsum(Jn) / Jn.sum(); late = cumJ > 0.8
        slip = rec[sl, 14] / np.maximum(rec[sl, 15], 1e-12); stuck = rec[sl, 13] / np.maximum(rec[sl, 12], 1)
        out["hooks"] = dict(duration_ms=1e3 * float(tt[e1] - tt[e0] + dts[e1]), Jn=float(Jn.sum()), Jt=Jt.sum(0).tolist(), Jt_abs=float(np.hypot(*Jt.sum(0))),
                            tn_ratio=float(np.hypot(*Jt.sum(0)) / Jn.sum()),
                            L_normal_mNms=(1e3 * Ln).tolist(), L_tangential_mNms=(1e3 * Ltc).tolist(), L_total_mNms=(1e3 * (Ln + Ltc)).tolist(),
                            L_normal_abs=1e3 * float(np.linalg.norm(Ln[:2])), L_tangential_abs=1e3 * float(np.linalg.norm(Ltc[:2])), Lz_mNms=1e3 * float((Ln + Ltc)[2]),
                            normal_centroid_rel_com_mm=(1e3 * ncen).tolist(), normal_centroid_horiz_mm=1e3 * float(np.hypot(*ncen[:2])),
                            slip_late_mps=float(np.average(slip[late], weights=Jn[late])), stuck_frac_late=float(np.average(stuck[late], weights=Jn[late])),
                            area_max_cm2=1e4 * float(rec[sl, 17].max()), pen_max_mm=1e3 * float(rec[sl, 16].max()), contacts_max=int(rec[sl, 12].max()),
                            fric_work_max_node=float(rec[:, 20].max()), fric_work_episode_J=float(rec[sl, 19].sum()))
        b = max(e0 - 1, 0); KE0 = rec[b, 26]
        Wf, Wpen, Wfr, Wd, Wg = (float(rec[b + 1:e1 + 1, c].sum()) for c in (21, 18, 19, 22, 23))
        dpsi = rec[e1, 24] - rec[b, 24]; dEpen = rec[e1, 27] - rec[b, 27]
        out["energy"] = dict(KE_before_J=float(KE0), KE_after_J=float(rec[e1, 26]), PE_change_J=float(Mt * G * (c_st[e1, 2] - c_st[b, 2])), psi_after_J=float(rec[e1, 24]),
                             Epen_after_J=float(rec[e1, 27]), friction_J=-Wfr, drag_J=-Wd, gravity_work_J=Wg, penalty_work_J=Wpen, internal_work_J=Wf,
                             viscoelastic_plus_prony_J=float(-(Wf + Wpen) - dpsi - dEpen), closure_J=float(rec[e1, 26] - KE0 - (Wf + Wpen + Wfr + Wd + Wg)))
        cen_tr = (Sx / np.maximum(Jn, 1e-30)[:, None]) - cc
        if cur is not None:
            idx = np.linspace(0, len(Jn) - 1, min(len(Jn), 400)).astype(int)
            cur[cname] = dict(t_ms=1e3 * (tt[sl][idx] - tt[e0]), cen_mm=1e3 * cen_tr[idx, :2], Jn_rate=Jn[idx] / dts[sl][idx], Ln_cum=1e3 * np.cumsum(np.cross(Sx - cc * Jn[:, None], [0, 0, 1.0]), 0)[idx],
                              Lt_cum=1e3 * np.cumsum(Lt - np.cross(cc, np.c_[Jt, np.zeros(len(Jt))]), 0)[idx])

    def edge(Z, out, V, T, ds):
        d = np.asarray(Z["start_R"]).T @ np.array([0, 0, -1.0]); q = np.sign(d) * (H - RAD) + RAD * d / np.linalg.norm(d)
        cen0 = V[T].mean(1) - ds.com; near = np.linalg.norm(cen0 - q, axis=1) < 0.025; jr = Z["jrun"]
        out["edge"] = dict(n_tets=int(near.sum()), J_min_substep=float(jr[near].min()), J_min_all=float(jr.min()), inverted_tets=int((jr < 0).sum()))
        X = Z["Xpk"].astype(float); sel = np.where(near)[0]; lam, J, vv = stretches(V, T, X, sel)
        out["edge"].update(frame_peak=int(Z["kpk"]), lam_min=float(lam[:, 0].min()), lam_min_p10=float(np.percentile(lam[:, 0], 10)), J_min_peak=float(J.min()))

    res = {}; cur = {}
    if mode == "drops":
        CASES = [(lev, kx, mu) for lev in ("u9", "e45") for kx in (1, 2) for mu in (0.3, 0.6)] + [("u9", 1, "el"), ("e45", 2, "el")]
        for dname, i in (("D1", 0), ("D3", 2)):
            res[dname] = dict(data=data_block(i), cases={})
            for lev, kx, mu in CASES:
                cname = f"{dname}_{lev}_k{kx}_m{mu if mu == 'el' else int(round(mu * 10))}"; fn = f"{OUT}/2b_{cname}.npz"
                if not os.path.exists(fn):
                    continue
                Z = np.load(fn); V, T, tri = Z["V"], Z["T"], Z["tri"]; ds = DS.DropSim(V, T, 0.140, tri=tri)
                out = dict(case=cname, level=lev, kx=kx, mu=mu, dt=float(Z["dt"]), sub=int(Z["sub"]), nodes=int(len(V)), **post_state(i, Z["R"], Z["c"], ds.inertia()))
                hooks(Z, out, cur, cname); edge(Z, out, V, T, ds); res[dname]["cases"][cname] = out
                print(cname, "|w| %.1f (data %.1f) vh %.2f vz %.2f gap %.1f mm tn %.3f (hooks %.3f) Ln %.1f Lt %.1f Lz %.2f slip %.2f stuck %.2f E_ve %.3f closure %.1e" % (
                    out["wb_abs"], res[dname]["data"]["wb_abs"], out["vh_b"], out["vz_b"], out["gap_to_data_mm"], out["tn_ratio"], out["hooks"]["tn_ratio"],
                    out["hooks"]["L_normal_abs"], out["hooks"]["L_tangential_abs"], out["hooks"]["Lz_mNms"], out["hooks"]["slip_late_mps"], out["hooks"]["stuck_frac_late"],
                    out["energy"]["viscoelastic_plus_prony_J"], out["energy"]["closure_J"]), flush=True)
        jdump(res, f"{OUT}/an2b.json"); jdump(cur, f"{OUT}/an2b_curves.json")
    elif mode == "foamdrop":
        for dname, i in (("D1", 0), ("D3", 2)):
            res[dname] = dict(data=data_block(i), cases={})
            for fn in sorted(f for f in os.listdir(OUT) if f.startswith(f"2c4_{dname}_")):
                Z = np.load(f"{OUT}/{fn}"); V, T, tri = Z["V"], Z["T"], Z["tri"]; ds = DS.DropSim(V, T, 0.140, tri=tri); cname = fn[4:-4]
                out = dict(case=cname, **post_state(i, Z["R"], Z["c"], ds.inertia())); hooks(Z, out, None, cname); res[dname]["cases"][cname] = out
                print(cname, "|w| %.1f (data %.1f) vh %.2f gap %.1f mm tn %.3f" % (out["wb_abs"], res[dname]["data"]["wb_abs"], out["vh_b"], out["gap_to_data_mm"], out["tn_ratio"]), flush=True)
        jdump(res, f"{OUT}/an2c4.json")
    else:
        ds = DS.DropSim(M9["V"], M9["T"], 0.140, tri=M9["tri"]); Ib = ds.inertia()
        res["data"] = data_block(1)
        for tag in ("level", "p05", "m05"):
            Z = np.load(f"{OUT}/d2tilt_{tag}.npz"); res[tag] = post_state(1, Z["R"], Z["c"], Ib); res[tag]["floor_tilt_deg"] = float(Z["angle_deg"])
            print("D2", tag, "vh_vec", np.round(res[tag]["vh_vec"], 3), "vh %.3f |w| %.1f gap %.1f" % (res[tag]["vh_b"], res[tag]["wb_abs"], res[tag]["gap_to_data_mm"]), flush=True)
        print("D2 data vh_vec", np.round(res["data"]["v_b"][:2], 3))
        jdump(res, f"{OUT}/an_d2tilt.json")
print("an done", mode)
