"""Stage 1B analysis (CPU): T1 poke 3 and T3 poke 5, 7 cases each. Writes out/an1b.json and out/an1b.npz (curves for the figures).
Measured force aligned to the pose record with D in {0, D_hat, 2 frames}: F_al(t) = F_raw(t - D) (D > 0: the force record leads).
Depth = data rest-surface height at the deepest tip position (90th percentile of the points within 15 mm) minus tip height.
"""
import os, sys, json, numpy as np
PH = os.path.expanduser("~/r2s_pokeflex/phys"); S1 = os.path.expanduser("~/r2s_pokeflex/stage1"); OUT = S1 + "/out"
sys.path.insert(0, PH)
from poke_real import load_take
from scipy.optimize import brentq

E0, NU = 63600.26, 0.1; MU = E0 / (2 * (1 + NU)); LAM = E0 * NU / ((1 + NU) * (1 - 2 * NU)); LNH = LAM + MU; ALPHA = 1 + MU / LNH
FPS = 30.0; THR = 1.5; SIG = 0.0027; NPT = 3000
A1 = json.load(open(f"{OUT}/data1a.json"))["1A1"]; DHAT = A1["D_hat_ms"] / 1e3
SHIFTS = {"D0": 0.0, "Dhat": DHAT, "D2f": 2.0 / FPS}
CASES = [("u9", 0.0, 2e4), ("r45", 0.0, 2e4), ("r30", 0.0, 2e4), ("u9", 0.002, 2e4), ("r45", 0.002, 2e4), ("r30", 0.002, 2e4), ("r30", 0.0, 4e4)]
HMM = {"u9": 9.0, "r45": 4.5, "r30": 3.0}
TARGETS = {"T1p3": 1, "T3p5": 3}
edges = np.arange(0.0, 0.1001, 0.005); m5080 = (edges[:-1] >= 0.05) & (edges[1:] <= 0.08)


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
    """Loading branch: points with F > 2 N; split at the middle depth; ratio of the fitted slopes (second half / first half)."""
    m = F > 2.0
    d, f = dep[m], F[m]
    if len(d) < 4:
        return np.nan
    mid = 0.5 * (d.min() + d.max()); a = d <= mid; b = d > mid
    if a.sum() < 2 or b.sum() < 2:
        k = len(d) // 2; a = np.arange(len(d)) < k; b = ~a
    s1 = np.polyfit(d[a], f[a], 1)[0]; s2 = np.polyfit(d[b], f[b], 1)[0]
    return float(s2 / s1) if s1 > 0 else np.nan


def trap(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def loop_dissipation(dep, F, kd):
    wl = trap(F[:kd + 1], dep[:kd + 1]); wu = -trap(F[kd:], dep[kd:])
    return float((wl - wu) / wl) if wl > 0 else np.nan, float(wl), float(wu)


def principal(V, T, X, sel):
    Dm = np.transpose(V[T[sel, 1:]] - V[T[sel, :1]], (0, 2, 1)); Ds = np.transpose(X[T[sel, 1:]] - X[T[sel, :1]], (0, 2, 1))
    Fm = Ds @ np.linalg.inv(Dm); C = np.transpose(Fm, (0, 2, 1)) @ Fm; lam = np.sqrt(np.clip(np.linalg.eigvalsh(C), 0, None)); J = np.linalg.det(Fm)
    vol = np.linalg.det(Dm) / 6.0; Ic = np.trace(C, axis1=1, axis2=2)
    psi = 0.5 * MU * (Ic - 3) + 0.5 * LNH * (J - ALPHA) ** 2 - 0.5 * LNH * (1 - ALPHA) ** 2
    return lam, J, float((psi * vol).sum())


res = dict(D_hat_ms=1e3 * DHAT, cases={}); cur = {}
for tname, n in TARGETS.items():
    tk = load_take(f"{PH}/takes/FoamDice_T{n}.npz"); pts = np.load(f"{PH}/takes/FoamDice_T{n}_frames.npz")["pts"].astype(float)
    Fraw = tk["F"][:, 2]; nf_all = len(Fraw)
    for lev, rf, wc in CASES:
        cname = f"{tname}_{lev}_f{int(rf * 1e3)}_w{int(wc / 1e4)}"; fn = f"{OUT}/1b_{cname}.npz"
        if not os.path.exists(fn):
            continue
        Z = np.load(fn); f0 = int(Z["f0"]); i0, i1 = int(Z["i0"]), int(Z["i1"]); w0, w1 = map(int, Z["win"]); sub = int(Z["sub"])
        V, T, tri = Z["V"], Z["T"], Z["tri"]; vol0 = np.linalg.det(V[T[:, 1:]] - V[T[:, :1]]) / 6.0
        fr = np.arange(i0, i1 + 1); tips = Z["tips"]; axes = Z["axes"]; z = tips[fr - f0, 2]; kd = int(np.argmin(z)); kdi = i0 + kd
        xy = tips[kdi - f0, :2]; rr = np.hypot(pts[i0][:, 0] - xy[0], pts[i0][:, 1] - xy[1]); s_rest = np.percentile(pts[i0][rr < 0.015, 2], 90)
        dep = 1e3 * (s_rest - z); pre = tk["F"][max(i0 - 3, 0):i0 + 2, 2].mean()
        Fs = Z["F"][fr - f0, 2]
        out = dict(case=cname, level_mm=HMM[lev], fillet_mm=1e3 * rf, wc=wc, frames=[i0, i1, kdi], depth_max_mm=float(dep.max()), peak_sim_N=float(Fs.max()),
                   dt=float(Z["dt"]), sub=sub, nodes=int(len(V)), tets=int(len(T)))
        for nm, sh in SHIFTS.items():
            Fm = np.interp(fr - sh * FPS, np.arange(nf_all), Fraw) - pre
            L = np.arange(len(fr)) <= kd
            sep_m = crossing_down(dep[kd:], Fm[kd:], THR); sep_s = crossing_down(dep[kd:], Fs[kd:], THR)
            dm, wlm, wum = loop_dissipation(dep, Fm, kd); ds_, wls, wus = loop_dissipation(dep, Fs, kd)
            out[nm] = dict(peak_meas_N=float(Fm.max()), peak_ratio=float(Fs.max() / Fm.max()), rms_load_N=float(np.sqrt(np.mean((Fs - Fm)[L] ** 2))),
                           bias_load_N=float(np.mean((Fs - Fm)[L])), rms_unload_N=float(np.sqrt(np.mean((Fs - Fm)[~L] ** 2))), bias_unload_N=float(np.mean((Fs - Fm)[~L])),
                           slope_ratio_meas=slope_ratio(dep[L], Fm[L]), slope_ratio_sim=slope_ratio(dep[L], Fs[L]),
                           sep_depth_meas_mm=float(sep_m), sep_depth_sim_mm=float(sep_s), loop_diss_meas=dm, loop_diss_sim=ds_, W_load_meas_J=1e-3 * wlm, W_load_sim_J=1e-3 * wls)
            if lev == "u9" and rf == 0 and wc == 2e4:
                cur[f"{tname}_Fmeas_{nm}"] = Fm
        cur[f"{tname}_dep"] = dep; cur[f"{cname}_F"] = Fs
        # inversion and penetration (substep records)
        JF = Z["JF"]; jrun = Z["jrun"]; jstep = Z["jstep"]
        invvol = np.array([vol0[JF[k] < 0].sum() for k in range(len(JF))]); cur[f"{cname}_invvol"] = 1e6 * invvol; cur[f"{cname}_jminfr"] = JF.min(1)
        rec = Z["rec"].astype(float); recf = Z["recf"]
        nsub = len(rec) // sub; rf_ = rec[:nsub * sub].reshape(nsub, sub, -1)
        Fend = rf_[:, :, 0:6].mean(1); Fside = rf_[:, :, 6:12].mean(1); mag = rf_[:, :, 23:25].mean(1)
        cur[f"{cname}_Fend_nz"] = Fend[:, 2]; cur[f"{cname}_Fend_tz"] = Fend[:, 5]; cur[f"{cname}_Fside_nz"] = Fside[:, 2]; cur[f"{cname}_Fside_mag"] = mag[:, 1]; cur[f"{cname}_Fend_mag"] = mag[:, 0]
        kpk = int(np.argmax(Fs))
        kj = int(np.argmin(jrun)); cj = V[T[kj]].mean(0)
        out.update(jmin_substep=float(jrun.min()), jmin_substep_frame=int(i0 + jstep[kj] // sub), frames_with_inversion=int((invvol > 0).sum()),
                   inv_vol_max_ml=1e6 * float(invvol.max()), inv_vol_max_frame=int(i0 + int(np.argmax(invvol))), tets_inverted_ever=int((jrun < 0).sum()),
                   end_pen_max_mm=1e3 * float(rec[:, 15].max()), side_pen_max_mm=1e3 * float(rec[:, 16].max()),
                   side_share_mag_at_peak=float(mag[kpk, 1] / max(mag[kpk].sum(), 1e-12)), side_share_axial_at_peak=float(Fside[kpk, 2] / max(Fend[kpk, 2] + Fend[kpk, 5] + Fside[kpk, 2], 1e-12)),
                   end_friction_axial_at_peak_N=float(Fend[kpk, 5]), side_contacts_frac=float(rf_[:, :, 13].sum() / max(rf_[:, :, 12:14].sum(), 1e-12)),
                   torus_contacts_max=float(rec[:, 14].max()), floor_pen_max_mm=1e3 * float(recf[:, 1].max()))
        # profile at the deepest frame (same estimator as stage 0)
        obs = observe_mesh(V, tri); X = Z["Xw"][kdi - f0 - w0].astype(float)
        pd = ringstats(pts[kdi], xy); ps = ringstats(obs(X, kdi), xy)
        out["profile_5080_median_mm"] = float(1e3 * np.nanmean(ps[m5080, 0] - pd[m5080, 0])); out["profile_5080_p90_mm"] = float(1e3 * np.nanmean(ps[m5080, 1] - pd[m5080, 1]))
        cur[f"{cname}_prof"] = ps[:, :2]; cur[f"{tname}_prof_data"] = pd[:, :2]
        # region under the end face at the deepest frame: principal stretches, strain energy
        tp = tips[kdi - f0]; ax = axes[kdi - f0]; cc = X[T].mean(1); h = (cc - tp) @ ax; rad = np.linalg.norm((cc - tp) - np.outer(h, ax), axis=1)
        sel = (rad <= 0.015) & (h <= 0.0) & (h >= -0.010)
        if sel.any():
            lam, J, en = principal(V, T, X, sel)
            out["under_end_face"] = dict(n_tets=int(sel.sum()), lam_min=float(lam[:, 0].min()), lam_min_median=float(np.median(lam[:, 0])), lam_max_median=float(np.median(lam[:, 2])),
                                         J_min=float(J.min()), J_median=float(np.median(J)), energy_J=en)
        # anchors
        anc = json.loads(str(Z["anchors"])); out["anchors"] = anc
        # tilt / flip (tracked body axis that is up at the start of the poke)
        R = Z["R"]; k0 = i0 - f0; up = int(np.argmax(np.abs(R[k0][2, :]))); sgn = np.sign(R[k0][2, up])
        tilt = np.degrees(np.arccos(np.clip(sgn * R[k0:, 2, up], -1, 1))); out["tilt_max_deg"] = float(tilt.max()); out["flipped"] = bool(tilt.max() > 90.0)
        out["tilt_at_end_deg"] = float(tilt[-1]); out["frames_after_poke"] = int(len(R) - 1 - (i1 - f0))
        cur[f"{cname}_tilt"] = tilt
        res["cases"][cname] = out; print(cname, "peak %.1f jmin %.3f inv %.2f ml pen %.2f mm prof %.1f tilt %.0f" % (
            out["peak_sim_N"], out["jmin_substep"], out["inv_vol_max_ml"], out["end_pen_max_mm"], out["profile_5080_median_mm"], out["tilt_max_deg"]), flush=True)
    # Richardson on the peak (fillet 0, wc 2e4)
    fam = [res["cases"].get(f"{tname}_{lev}_f0_w2") for lev in ("u9", "r45", "r30")]
    if all(fam):
        h = np.array([9.0, 4.5, 3.0]); f = np.array([c["peak_sim_N"] for c in fam]); rich = dict(h_mm=h.tolist(), peak_N=f.tolist())
        r12, r23 = f[0] - f[1], f[1] - f[2]
        g = lambda p: r12 * (h[1] ** p - h[2] ** p) - r23 * (h[0] ** p - h[1] ** p)
        rich["monotone"] = bool(r12 * r23 > 0)
        try:
            p = brentq(g, 0.05, 8.0); C = r23 / (h[1] ** p - h[2] ** p); f0x = f[2] - C * h[2] ** p
            rich.update(order=float(p), extrapolated_N=float(f0x), gci_fine_N=float(1.25 * abs(r23) / ((h[1] / h[2]) ** p - 1.0)))
        except Exception as e:
            rich.update(order=None, note="no root for the observed order in [0.05, 8]: " + repr(e)[:80])
        rich["rel_change_3_vs_45"] = float(abs(r23) / f[1]); rich["third_rule"] = bool(abs(r23) <= abs(r12) / 3.0)
        res[f"richardson_{tname}"] = rich; print(tname, rich, flush=True)
json.dump(res, open(f"{OUT}/an1b.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))
np.savez_compressed(f"{OUT}/an1b.npz", **{k: np.asarray(v, float) for k, v in cur.items()}, edges=edges)
print("an1b done")
