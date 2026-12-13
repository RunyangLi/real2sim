"""Stage 0.0.2-0.0.5 and the data-only parts of 0.3: measured force (frame, reference point, bias, noise, drift), time offset between robot
data and meshes, tool-tip offset at contact onset, reconstructed size and table height, pull-out loads, residual dent, poke speed and
eccentricity. Measured data only (no simulation). Output: out/data_diag.json and out/data_diag.npz (curves for plots).
"""
import os, sys, json, numpy as np
PH = os.path.expanduser("~/r2s_pokeflex/phys"); DA = os.path.expanduser("~/pokeflex_work/data"); OUT = os.path.expanduser("~/r2s_pokeflex/stage0/out")
sys.path.insert(0, PH)
from poke_real import load_take, P
from poke_obj import split_by_force
import drop_data as DD

M = np.load(f"{PH}/takes/dice_mesh_u9.npz"); H, RAD = M["H"].astype(float), float(M["RAD"])
FPS = 30.0; res = dict(takes={}, pokes=[], pooled={}); cur = {}
ring = lambda pts, xy, lo, hi: pts[(np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1]) >= lo) & (np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1]) < hi)]
p90 = lambda a: float(np.percentile(a[:, 2], 90)) if len(a) > 5 else np.nan
nc_all = []; trq_rows = []
for n in range(1, 9):
    tk = load_take(f"{PH}/takes/FoamDice_T{n}.npz"); raw = np.load(f"{PH}/takes/FoamDice_T{n}.npz")
    F = tk["F"]; Tq = raw["F"][:, 3:].astype(float) @ P.T; tip = tk["tip"]; nf = len(F)
    pts = np.load(f"{PH}/takes/FoamDice_T{n}_frames.npz")["pts"].astype(float)
    rj = json.load(open(f"{DA}/FoamDice_T{n}/robot_data.json"))
    WE = np.array([r["T_WE"] for r in rj], float); WT = np.array([r["T_WT"] for r in rj], float)
    ET = np.linalg.inv(WE) @ WT
    runs = split_by_force(F[:, 2]); top0 = float(np.percentile(pts[0][:, 2], 99.5))
    trunc = runs[0][0] == 0 and (F[0, 2] - np.median(F[:, 2]) > 2.0 or tip[0, 2] < tk["top"][0] + 0.002)
    inrun = np.zeros(nf, bool)
    for i0, i1 in runs:
        inrun[max(i0 - 2, 0):i1 + 3] = True
    nc = (~inrun) & (tip[:, 2] > top0 + 0.010)
    nc_all.append(np.c_[np.full(nc.sum(), n), tip[nc], F[nc], Tq[nc]])
    # rest pose and size from the first rest frame
    f0 = runs[1][0] if trunc else runs[0][0]
    R0, t0, rms0, d0 = DD.init_pose(pts[f0], H, RAD)
    qb = (pts[f0] - t0) @ R0; ext = np.percentile(qb, 99.5, 0) - np.percentile(qb, 0.5, 0)
    vert = int(np.argmax(np.abs(R0[2, :])))
    low = float(DD.low_point(R0[None], t0[None], H, RAD)[0]); top_fit = float(t0[2] + (np.abs(R0[2, :]) * (H - RAD)).sum() + RAD)
    res["takes"][n] = dict(frames=nf, runs=[list(map(int, r)) for r in runs], truncated_first=bool(trunc), noncontact_frames=int(nc.sum()),
                           tool_offset_in_flange_mm=(1e3 * ET[:, :3, 3].mean(0)).round(2).tolist(), tool_offset_std_mm=(1e3 * ET[:, :3, 3].std(0)).round(3).tolist(),
                           tool_axis_in_flange=ET[:, :3, 2].mean(0).round(4).tolist(),
                           rest_frame=int(f0), sdf_rms_mm=1e3 * rms0, sdf_median_signed_mm=1e3 * float(np.median(d0)),
                           extent_body_mm=(1e3 * ext).round(1).tolist(), vertical_axis=vert, fitted_low_point_mm=1e3 * low,
                           fitted_top_mm=1e3 * top_fit, data_top_p995_mm=1e3 * top0)
    Rprev, tprev = R0, t0
    for p, (i0, i1) in enumerate(runs):
        if p == 0 and trunc:
            continue
        Rp, tp_, rmsp, _ = DD.fit_pose(pts[i0], H, RAD, Rprev, tprev); Rprev, tprev = Rp, tp_
        base = F[max(i0 - 3, 0):i0 + 2].mean(0); bT = Tq[max(i0 - 3, 0):i0 + 2].mean(0)
        Fz = F[i0:i1 + 1, 2] - base[2]; z = tip[i0:i1 + 1, 2]; kd = int(np.argmin(z)); kdi = i0 + kd
        xy = tip[kdi, :2]; s_rest = p90(ring(pts[i0], xy, 0.0, 0.015)); dep = s_rest - z
        # contact onset: linear F-depth fit for 2 N < F < 20 N on loading
        L = np.arange(kd + 1); m = (Fz[L] > 2) & (Fz[L] < 20)
        d0c = np.nan
        if m.sum() >= 3:
            a, b = np.polyfit(dep[L][m], Fz[L][m], 1); d0c = -b / a
        # time offset camera vs robot: ring height 12-25 mm around the stick vs tip height, loading frames
        on = int(np.argmax(Fz > 2.0)); Lf = np.arange(on, kd + 1)
        h = np.array([p90(ring(pts[i0 + j], tip[i0 + j, :2], 0.012, 0.025)) for j in range(len(z))])
        best = (np.nan, np.nan); rr = []
        if len(Lf) >= 5 and np.isfinite(h[Lf]).all():
            for dl in np.arange(-2.0, 2.01, 0.1):
                zs = np.interp(i0 + Lf - dl, np.arange(nf), tip[:, 2]); c = np.polyfit(zs, h[Lf], 2); r_ = h[Lf] - np.polyval(c, zs)
                rr.append((float(np.sqrt(np.mean(r_**2))), float(dl)))
            best = min(rr)
        # unloading / pull-out
        U = np.arange(kd, len(z)); Fh = np.linalg.norm(F[i0:i1 + 1, :2] - base[:2], axis=1); Tn = np.linalg.norm(Tq[i0:i1 + 1] - bT, axis=1)
        dz = -np.diff(z); Fm = 0.5 * (Fz[1:] + Fz[:-1]); wl = float((Fm[:kd] * dz[:kd]).sum()); wu = float((Fm[kd:] * dz[kd:]).sum())
        post = [j for j in range(i1 + 1, min(i1 + 6, nf)) if tip[j, 2] > top0 + 0.005]
        drift = (F[post].mean(0) - base).tolist() if post else [np.nan] * 3
        # eccentricity and distance to the side faces in the body frame
        qtip = (np.r_[xy, tp_[2]] - tp_) @ Rp; hor = [k for k in range(3) if k != int(np.argmax(np.abs(Rp[2, :])))]
        edge = float(min(H[k] - abs(qtip[k]) for k in hor))
        speed = float(np.median(-np.diff(z[on:kd + 1])) * FPS) if kd > on else np.nan
        # residual dent after the stick leaves, at the deepest xy, until the next poke or the end
        nxt = runs[p + 1][0] if p + 1 < len(runs) else nf
        after = [j for j in range(kdi + 1, nxt) if tip[j, 2] > s_rest + 0.005]
        rec = [(j - kdi, 1e3 * (s_rest - p90(ring(pts[j], xy, 0.0, 0.015)))) for j in after]
        pre_noise = float(np.std([p90(ring(pts[j], xy, 0.0, 0.015)) for j in range(max(i0 - 3, 0), i0 + 1)]) * 1e3)
        row = dict(take=n, poke=p + 1, i0=int(i0), i1=int(i1), kd=int(kdi), peak_N=float(Fz.max()), depth_mm=1e3 * float(dep.max()),
                   onset_depth_mm=1e3 * d0c if np.isfinite(d0c) else None, sync_offset_frames=best[1], sync_resid_mm=1e3 * best[0] if np.isfinite(best[0]) else None,
                   F_kd_pm1_rel=[float((Fz[kd - 1] - Fz[kd]) / Fz[kd]) if kd > 0 else None, float((Fz[kd + 1] - Fz[kd]) / Fz[kd]) if kd + 1 < len(z) else None],
                   dFdt_rms_rel=float(np.sqrt(np.mean(np.diff(Fz[:kd + 1]) ** 2)) / Fz.max()) if kd > 1 else None,
                   min_Fz_unload_N=float(Fz[U].min()), max_Fh_unload_N=float(Fh[U].max()), max_Fh_N=float(Fh.max()), max_T_unload_Nm=float(Tn[U].max()),
                   W_load_J=wl, W_unload_J=wu, baseline_drift_N=drift, ecc_mm=1e3 * float(np.hypot(*(xy - tp_[:2]))), edge_dist_mm=1e3 * edge,
                   load_speed_mm_s=1e3 * speed, pose_rms_mm=1e3 * rmsp, dent_recovery=[(int(a), round(float(b), 1)) for a, b in rec], dent_noise_mm=pre_noise)
        res["pokes"].append(row)
        cur[f"T{n}p{p + 1}_Fz"] = Fz; cur[f"T{n}p{p + 1}_dep"] = dep; cur[f"T{n}p{p + 1}_ring"] = h; cur[f"T{n}p{p + 1}_tipz"] = z
        # torque reference: tau - bias = r x (F - bias), loading+unloading frames with force above 5 N
        k = Fz > 5
        trq_rows.append(np.c_[F[i0:i1 + 1][k] - base, Tq[i0:i1 + 1][k] - bT])
NC = np.concatenate(nc_all); cur["noncontact"] = NC
# bias and noise in contact-free frames (columns: take, tip xyz, F xyz, T xyz)
res["pooled"]["noncontact_n"] = int(len(NC)); res["pooled"]["tipz_range_mm"] = [1e3 * float(NC[:, 3].min()), 1e3 * float(NC[:, 3].max())]
per = {}
for n in range(1, 9):
    s = NC[NC[:, 0] == n]
    if len(s) < 5:
        continue
    A = np.c_[np.ones(len(s)), s[:, 1:4] - s[:, 1:4].mean(0)]; c, *_ = np.linalg.lstsq(A, s[:, 6], rcond=None)
    per[n] = dict(n=int(len(s)), F_mean=s[:, 4:7].mean(0).round(3).tolist(), F_std=s[:, 4:7].std(0).round(3).tolist(), T_mean=s[:, 7:10].mean(0).round(4).tolist(),
                  T_std=s[:, 7:10].std(0).round(4).tolist(), Fz_slope_N_per_m=c[1:].round(1).tolist(), Fz_resid_std=float(np.std(s[:, 6] - A @ c)),
                  tipz_range_mm=[1e3 * float(s[:, 3].min()), 1e3 * float(s[:, 3].max())])
res["pooled"]["noncontact_per_take"] = per
TR = np.concatenate(trq_rows); Fv, Tv = TR[:, :3], TR[:, 3:]
A = np.concatenate([np.array([[0, f[2], -f[1]], [-f[2], 0, f[0]], [f[1], -f[0], 0]]) for f in Fv])      # r x f = -f x r
rvec, *_ = np.linalg.lstsq(A, Tv.ravel(), rcond=None); resid = Tv.ravel() - A @ rvec
res["pooled"]["torque_ref_fit"] = dict(r_mm=(1e3 * rvec).round(1).tolist(), resid_rms_Nm=float(np.sqrt(np.mean(resid**2))), T_rms_Nm=float(np.sqrt(np.mean(Tv**2))),
                                       n=int(len(Fv)), Fh_rms_N=float(np.sqrt(np.mean(Fv[:, 0] ** 2 + Fv[:, 1] ** 2))), Fz_rms_N=float(np.sqrt(np.mean(Fv[:, 2] ** 2))))
# drop size: median signed distance of the flight-frame points to the fitted rounded box
dd = DD.load_drops(f"{PH}/takes/FoamDice_drops.npz"); Pz = np.load(f"{PH}/takes/drop_poses.npz"); dsz = []
for i, d in enumerate(dd):
    R, t, low = Pz["R%d" % i], Pz["t%d" % i], Pz["low%d" % i]; v = []
    for j in range(len(t)):
        if low[j] > 0.03:
            q = (d["pts"][j] - t[j]) @ R[j]; v.append((np.median(DD.rbox_sdf(q, H, RAD)), *(np.percentile(q, 99.5, 0) - np.percentile(q, 0.5, 0))))
    v = np.array(v); dsz.append(dict(drop=i + 1, frames=len(v), median_signed_mm=1e3 * float(np.median(v[:, 0])), extent_mm=(1e3 * np.median(v[:, 1:], 0)).round(1).tolist()))
res["drops_size"] = dsz; res["sim_body"] = dict(edge_mm=(2e3 * H).round(2).tolist(), RAD_mm=1e3 * RAD)
json.dump(res, open(f"{OUT}/data_diag.json", "w"), indent=1, default=lambda o: None if o is None else float(o))
np.savez_compressed(f"{OUT}/data_diag.npz", **{k: np.asarray(v, float) for k, v in cur.items()})
print("done", len(res["pokes"]), "pokes")
