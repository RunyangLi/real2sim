"""Stage 0 analysis of the hooked runs (CPU). Writes out/an.json (numbers) and out/an.npz (curves for figures).
  A  0.1 pokes: T1 poke 3, base vs x0.75: force-depth curves, peaks, loading/unloading errors, surface height profile at the deepest frame
     (data and simulation through the same estimator: points with z > 60 mm, median and 90th percentile per 5 mm ring), eccentricity, anchoring,
     penetrations, J_det; table reaction vs stick force check.
  B  0.3 inversion: T1 poke 3 and T3 poke 5: per frame inverted tets (J_det < 0), reference volume, location relative to the stick end, timing
     against force peak, penetration and tilt.
  C  0.1/0.2 drops: measured and simulated (base, x0.75, start-pose perturbations) through one pipeline: surface points + noise -> rounded-box
     pose tracking -> flight-window fits of v and omega -> contact impulse J and angular impulse dL about the centre; window and inertia
     sensitivity; simulated contact impulses from the hooks (normal/tangential, angular parts, centroid, duration, slip).
  D  timing of T_WT against T_WE.
"""
import os, sys, json, numpy as np
PH = os.path.expanduser("~/r2s_pokeflex/phys"); S0 = os.path.expanduser("~/r2s_pokeflex/stage0"); OUT = S0 + "/out"; DA = os.path.expanduser("~/pokeflex_work/data")
sys.path.insert(0, PH)
import drop_data as DD, drop_sim as DS
from poke_real import load_take
from drop_eval import DropProblem
from scipy.spatial.transform import Rotation as Rot

M = np.load(f"{PH}/takes/dice_mesh_u9.npz"); V, T, tri, H, RAD = M["V"], M["T"], M["tri"], M["H"].astype(float), float(M["RAD"])
ds = DS.DropSim(V, T, 0.140, tri=tri); mn = ds.masses(); Ib = ds.inertia(); MASS = 0.140; vol0 = ds.vol; FPS_P = 30.0
det0 = np.linalg.det(V[T[:, 1:]] - V[T[:, :1]]); surf = np.unique(tri)
rng = np.random.default_rng(0); SIG = 0.0027; NPT = 3000
A_ = 0.5 * np.linalg.norm(np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]]), axis=1)
TS = rng.choice(len(tri), NPT, p=A_ / A_.sum()); U2 = rng.random((NPT, 2)); U2[U2.sum(1) > 1] = 1 - U2[U2.sum(1) > 1]
BW = np.c_[1 - U2.sum(1), U2]


def observe(X, k):
    """Simulated observation: area-uniform surface points of the deformed mesh plus isotropic noise of 2.7 mm (the rest-frame SDF fit rms)."""
    p = (BW[:, :1] * X[tri[TS, 0]] + BW[:, 1:2] * X[tri[TS, 1]] + BW[:, 2:] * X[tri[TS, 2]])
    return p + np.random.default_rng(1000 + k).normal(0, SIG, p.shape)


def jdet(X):
    return np.linalg.det(X[T[:, 1:]] - X[T[:, :1]]) / det0


def ringstats(P, xy, edges):
    r = np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]); out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (r >= lo) & (r < hi) & (P[:, 2] > 0.06)
        out.append((np.median(P[m, 2]), np.percentile(P[m, 2], 90), m.sum()) if m.sum() >= 5 else (np.nan, np.nan, m.sum()))
    return np.array(out)


res = {}; cur = {}
# ------------------------------------------------------------------------------------------------ A: T1 poke 3, base vs x0.75
tk = load_take(f"{PH}/takes/FoamDice_T1.npz"); pts = np.load(f"{PH}/takes/FoamDice_T1_frames.npz")["pts"].astype(float)
B = np.load(f"{OUT}/poke_T1_s1.npz"); S = np.load(f"{OUT}/poke_T1_s0.75.npz"); f0 = int(B["f0"]); runs = B["runs"]; pnum = list(B["pnum"])
p = pnum.index(3); i0, i1 = map(int, runs[p]); fr = np.arange(i0, i1 + 1)
base = tk["F"][max(i0 - 3, 0):i0 + 2, 2].mean(); Fm = tk["F"][fr, 2] - base; z = tk["tip"][fr, 2]; kd = int(np.argmin(z)); kdi = i0 + kd
xy = tk["tip"][kdi, :2]; rr = np.hypot(pts[i0][:, 0] - xy[0], pts[i0][:, 1] - xy[1]); s_rest = np.percentile(pts[i0][rr < 0.015, 2], 90); dep = s_rest - z
edges = np.arange(0.0, 0.1001, 0.005); prof = {"data": ringstats(pts[kdi], xy, edges)}
A = {}
for tag, R_ in (("base", B), ("x0.75", S)):
    Fs = R_["F"][fr - f0, 2]; X = R_["X"]; rec = R_["rec"][fr - f0]
    load = np.arange(len(fr)) <= kd
    J = np.array([jdet(X[i - f0].astype(float)) for i in fr]); jmin = J.min(1)
    prof[tag] = ringstats(observe(X[kdi - f0].astype(float), kdi), xy, edges)
    m5080 = (edges[:-1] >= 0.05) & (edges[1:] <= 0.08)
    A[tag] = dict(peak_N=float(Fs.max()), peak_meas_N=float(Fm.max()), peak_ratio_to_meas=float(Fs.max() / Fm.max()),
                  rms_load_N=float(np.sqrt(np.mean((Fs - Fm)[load] ** 2))), rms_unload_N=float(np.sqrt(np.mean((Fs - Fm)[~load] ** 2))),
                  bias_load_N=float(np.mean((Fs - Fm)[load])), bias_unload_N=float(np.mean((Fs - Fm)[~load])),
                  stick_pen_max_mm=1e3 * float(rec[:, 0].max()), floor_pen_max_mm=1e3 * float(rec[:, 1].max()), side_contact_frac=float(rec[:, 3].sum() / max(rec[:, 2].sum(), 1e-9)),
                  jmin=float(jmin.min()), frames_inverted=int((jmin < 0).sum()),
                  height_5080_median_signed_mm=float(1e3 * np.nanmean(prof[tag][m5080, 0] - prof["data"][m5080, 0])),
                  height_5080_p90_signed_mm=float(1e3 * np.nanmean(prof[tag][m5080, 1] - prof["data"][m5080, 1])),
                  floor_minus_stick_at_peak_N=float(R_["Ffloor"][kdi - f0] - R_["F"][kdi - f0, 2]), Mg_N=MASS * 9.81)
    cur[f"T1p3_F_{tag}"] = Fs; cur[f"T1p3_jmin_{tag}"] = jmin; cur[f"T1p3_stickpen_{tag}"] = rec[:, 0]
A["peak_ratio_x075_over_base"] = A["x0.75"]["peak_N"] / A["base"]["peak_N"]
m5080 = (edges[:-1] >= 0.05) & (edges[1:] <= 0.08)
A["profile_change_5080_median_mm"] = float(1e3 * np.nanmean(prof["x0.75"][m5080, 0] - prof["base"][m5080, 0]))
A["profile_change_5080_p90_mm"] = float(1e3 * np.nanmean(prof["x0.75"][m5080, 1] - prof["base"][m5080, 1]))
anc = B["anchors"]; A["anchor_at_poke3"] = anc[anc[:, 0] == i0 - f0].tolist(); A["anchors_all"] = anc.tolist(); A["frames"] = [int(i0), int(i1), int(kdi)]
A["depth_max_mm"] = 1e3 * float(dep.max()); A["tip_xy_minus_centre_note"] = "eccentricity from data_diag.json"
res["A"] = A; cur["T1p3_Fmeas"] = Fm; cur["T1p3_dep"] = dep; cur["T1p3_tipz"] = z; cur["prof_edges"] = edges
for k_, v_ in prof.items():
    cur[f"prof_{k_}"] = v_
# ------------------------------------------------------------------------------------------------ B: inversion, T1 poke 3 and T3 poke 5
Bres = {}
cen0 = V[T].mean(1)
for name, fn, pk in (("T1p3", "poke_T1_s1", 3), ("T3p5", "poke_T3_s1", 5)):
    R_ = np.load(f"{OUT}/{fn}.npz"); f0_ = int(R_["f0"]); runs_ = R_["runs"]; pn_ = list(R_["pnum"]); a, b = map(int, runs_[pn_.index(pk)])
    tipn = R_["tips"]; Fz = R_["F"][:, 2]; rec = R_["rec"]; X = R_["X"]
    rows = []; first = None
    for i in range(a, b + 1):
        x = X[i - f0_].astype(float); J = jdet(x); inv = J < 0
        tp = tipn[i - f0_]; c = x[T].mean(1); q = c - tp; ax = np.array([0, 0, 1.0])
        h = q @ ax; rad = np.linalg.norm(q - np.outer(h, ax), axis=1)
        com = (mn[:, None] * x).sum(0) / mn.sum(); Am = ((x - com) * mn[:, None]).T @ (V - (mn[:, None] * V).sum(0) / mn.sum())
        Uu, _, Vt = np.linalg.svd(Am); Rr = Uu @ np.diag([1, 1, np.sign(np.linalg.det(Uu @ Vt))]) @ Vt
        tilt = float(np.degrees(np.arccos(np.clip(np.abs(Rr[:, int(np.argmax(np.abs(Rr[2, :])))]) @ [0, 0, 1], -1, 1))))
        row = dict(frame=i, n_inv=int(inv.sum()), vol_inv_ml=1e6 * float(vol0[inv].sum()), Jmin=float(J.min()), F=float(Fz[i - f0_]), stick_pen_mm=1e3 * float(rec[i - f0_, 0]),
                   floor_pen_mm=1e3 * float(rec[i - f0_, 1]), tilt_deg=tilt, tip_z_mm=1e3 * float(tp[2]))
        if inv.any():
            row.update(inv_rad_mm=[1e3 * float(np.percentile(rad[inv], q_)) for q_ in (10, 50, 90)], inv_h_mm=[1e3 * float(np.percentile(h[inv], q_)) for q_ in (10, 50, 90)],
                       inv_z_mm=[1e3 * float(np.percentile(c[inv, 2], q_)) for q_ in (10, 50, 90)],
                       frac_under_edge=float(vol0[inv & (np.abs(rad - 0.010) < 0.006) & (h < 0.0) & (h > -0.02)].sum() / vol0[inv].sum()),
                       frac_near_floor=float(vol0[inv & (c[:, 2] < 0.015)].sum() / vol0[inv].sum()))
            first = first if first is not None else i
        rows.append(row)
    Fseg = Fz[a - f0_:b - f0_ + 1]
    Bres[name] = dict(frames=[a, b], first_inverted_frame=first, frames_inverted=int(sum(r["n_inv"] > 0 for r in rows)), force_peak_frame=int(a + np.argmax(Fseg)),
                      deepest_frame=int(a + np.argmin(tipn[a - f0_:b - f0_ + 1, 2])), rows=rows)
res["B"] = Bres
# ------------------------------------------------------------------------------------------------ C: drops
FL = np.load(f"{PH}/takes/drop_flight.npz")
dp = DropProblem(f"{PH}/takes/FoamDice_drops.npz", f"{PH}/takes/dice_mesh_u9.npz", f"{PH}/takes/drop_poses.npz", f"{PH}/takes/drop_flight.npz")
G, K = dp.g_eff, dp.k; FPS = 60.0


def support(R, t):
    d = R.T @ np.array([0, 0, -1.0]); q = np.sign(d) * (H - RAD) + RAD * d / np.linalg.norm(d); return R @ q + t


def windows(R, t, low, thr, nfit, start=0):
    """First impact after `start`: pre-flight = frames before the first frame with low <= thr; post-flight = following frames with low > thr."""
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


def account(R, t, low, thr, nfit, Iscale=1.0, start=0):
    a0, a1, b0, b1, jc = windows(R, t, low, thr, nfit, start)
    if a1 - a0 < 2 or b1 - b0 < 3:
        return None
    fpre = DD.fit_flights([t[a0:a1 + 1]], g_eff=G, k=K); s = fpre["states"][0]; _, vel = DD.flight(s[:3], s[3:], G, K, a1 - a0 + 1); v_a = vel[-1]
    fpost = DD.fit_flights([t[b0:b1 + 1]], g_eff=G, k=K); v_b = fpost["states"][0][3:]
    Ra, w_a = DropProblem._spin_fit(R[a0:a1 + 1]); Rb, w_b = DropProblem._spin_fit(R[b0:b1 + 1])
    Rb0 = Rot.from_rotvec(-w_b * (b1 - b0) / FPS).as_matrix() @ Rb                                  # orientation at b0
    dtw = (b0 - a1) / FPS; drag = MASS * K * 0.5 * (np.linalg.norm(v_a) * v_a + np.linalg.norm(v_b) * v_b) * dtw
    Jc = MASS * (v_b - v_a) + MASS * np.array([0, 0, G]) * dtw + drag
    Iw_a = Iscale * Ra @ Ib @ Ra.T; Iw_b = Iscale * Rb0 @ Ib @ Rb0.T; dL = Iw_b @ w_b - Iw_a @ w_a
    rg = support(Ra, t[a1]) - t[a1]; Jn = np.array([0, 0, Jc[2]]); Jt = np.array([Jc[0], Jc[1], 0.0])
    reff = np.cross(Jc, dL) / (Jc @ Jc)
    return dict(win=[int(a0), int(a1), int(b0), int(b1)], v_a=v_a, v_b=v_b, w_a=w_a, w_b=w_b, J=Jc, dL=dL, r_geo=rg, dL_geo_n=np.cross(rg, Jn), dL_geo_t=np.cross(rg, Jt),
                r_eff=reff, vh_b=float(np.hypot(*v_b[:2])), wb=float(np.linalg.norm(w_b)), h_geo=float(-rg[2]), dtw=dtw,
                pre_rms_mm=1e3 * fpre["rms"], post_rms_mm=1e3 * fpost["rms"])


def summarize(acc):
    keys = ["v_a", "v_b", "w_a", "w_b", "J", "dL", "r_eff", "r_geo", "dL_geo_n", "dL_geo_t"]
    good = [a for a in acc if a is not None]
    return {k: dict(med=np.median([a[k] for a in good], 0).tolist(), lo=np.min([a[k] for a in good], 0).tolist(), hi=np.max([a[k] for a in good], 0).tolist()) for k in keys} | \
        dict(n=len(good), vh_b=[float(np.median([a["vh_b"] for a in good])), float(min(a["vh_b"] for a in good)), float(max(a["vh_b"] for a in good))],
             wb=[float(np.median([a["wb"] for a in good])), float(min(a["wb"] for a in good)), float(max(a["wb"] for a in good))],
             h_geo=float(np.median([a["h_geo"] for a in good])), win=[a["win"] for a in good][:3])


VAR = [(thr, nf) for thr in (0.02, 0.03, 0.04) for nf in (0, 8, 5)]
Cres = {}
for i in range(3):
    j0 = dp.start[i]["j0"]; zf = dp.start[i]["zf"]; Pz = dp.poses[i]; R_d, t_d = Pz["R"], Pz["t"]; low_d = DD.low_point(R_d, t_d, H, RAD) - zf
    st0 = [int(m_[1]) for m_ in FL["meta"] if int(m_[0]) == i][0]                                  # first frame of the first flight segment
    out = dict(j0=int(j0), zf=zf)
    out["data"] = summarize([account(R_d, t_d, low_d, thr, nf, start=st0) for thr, nf in VAR])
    out["data_I+20"] = summarize([account(R_d, t_d, low_d, thr, nf, 1.2, start=st0) for thr, nf in VAR])
    out["data_I-20"] = summarize([account(R_d, t_d, low_d, thr, nf, 0.8, start=st0) for thr, nf in VAR])
    # simulated, full-state truth (all nodes) and through the observation pipeline; frames before j0 are taken from the data so the pre-flight window matches
    for tag in ("s1", "s0.75", "p0+1", "p0-1", "p1+1", "p1-1"):
        Z = np.load(f"{OUT}/drop{i}_{tag}.npz"); Rs, cs = Z["R"], Z["c"]
        Rcat = np.concatenate([R_d[:j0], Rs]); tcat = np.concatenate([t_d[:j0], cs]); lowc = DD.low_point(Rcat, tcat, H, RAD) - zf
        out[f"sim_{tag}_truth"] = summarize([account(Rcat, tcat, lowc, thr, nf, start=st0) for thr, nf in VAR])
        if tag in ("s1", "s0.75"):
            X = Z["X"].astype(float); Ro = np.zeros_like(Rs); to = np.zeros_like(cs)
            Ro[0], to[0], _, _ = DD.fit_pose(observe(X[0], 0), H, RAD, Rs[0], cs[0])
            for k in range(1, len(X)):
                Ro[k], to[k], _, _ = DD.fit_pose(observe(X[k], k), H, RAD, Ro[k - 1], to[k - 1])
            Rcat = np.concatenate([R_d[:j0], Ro]); tcat = np.concatenate([t_d[:j0], to]); lowc = DD.low_point(Rcat, tcat, H, RAD) - zf
            out[f"sim_{tag}_observed"] = summarize([account(Rcat, tcat, lowc, thr, nf, start=st0) for thr, nf in VAR])
            # hooks: impulses of the first contact episode, about the instantaneous centre
            rc = Z["rec"]; dt = float(Z["dt"]); Mtot = float(Z["M"]); c_st = rc[:, 9:12] / Mtot; on = np.where(rc[:, 0] > 0)[0]
            gaps = np.where(np.diff(on) * dt > 0.005)[0]; ep = on[: (gaps[0] + 1 if len(gaps) else len(on))]
            sl = slice(ep[0], ep[-1] + 1); Jn = rc[sl, 0]; Jt = rc[sl, 1:3]; Sx = rc[sl, 3:6]; Lt = rc[sl, 6:9]; cc = c_st[sl]
            Ln = np.cross(Sx - cc * Jn[:, None], np.array([0, 0, 1.0])); Ltc = Lt - np.cross(cc, np.c_[Jt, np.zeros(len(Jt))])
            cumJ = np.cumsum(Jn) / Jn.sum(); late = cumJ > 0.8
            slip = rc[sl, 14] / np.maximum(rc[sl, 15], 1e-12); stuck = rc[sl, 13] / np.maximum(rc[sl, 12], 1)
            low_s = DD.low_point(Rs, cs, H, RAD) - zf
            out[f"hooks_{tag}"] = dict(episode_ms=[1e3 * ep[0] * dt, 1e3 * (ep[-1] + 1) * dt], duration_ms=1e3 * (ep[-1] - ep[0] + 1) * dt,
                                        Jn=float(Jn.sum()), Jt=Jt.sum(0).tolist(), dL_normal=Ln.sum(0).tolist(), dL_tangential=Ltc.sum(0).tolist(),
                                        centroid_minus_com_at_peak=((Sx[np.argmax(Jn)] / Jn.max()) - cc[np.argmax(Jn)]).tolist(),
                                        normal_centroid_rel_com=((Sx.sum(0) / Jn.sum()) - cc[len(cc) // 2]).tolist(),
                                        slip_late_mps=float(np.average(slip[late], weights=Jn[late])), stuck_frac_late=float(np.average(stuck[late], weights=Jn[late])),
                                        slip_last_mps=float(slip[-1]), pen_max_mm=1e3 * float(rc[sl, 16].max()), max_compression_rigidfit_mm=-1e3 * float(low_s.min()),
                                        n_episodes=int(len(gaps) + 1))
            ne = dp.end[i] - j0 + 1; zo = t_d[j0:j0 + len(cs), 2]
            out[f"height_rms_{tag}_mm"] = 1e3 * float(np.sqrt(np.mean((cs[1:ne, 2] - zo[1:ne]) ** 2)))
            cur[f"D{i}_{tag}_zs"] = cs[:, 2]; cur[f"D{i}_zo"] = t_d[:, 2]; cur[f"D{i}_j0"] = np.array([j0])
    out["data_max_compression_rigidfit_mm"] = -1e3 * float(low_d[j0:].min())
    Cres[i] = out
res["C"] = Cres
# ------------------------------------------------------------------------------------------------ D: T_WT vs T_WE timing
Dres = {}
for n in range(1, 9):
    rj = json.load(open(f"{DA}/FoamDice_T{n}/robot_data.json")); WE = np.array([r["T_WE"] for r in rj], float); WT = np.array([r["T_WT"] for r in rj], float)
    ET = np.linalg.inv(WE) @ WT; dz = ET[:, 2, 3] - ET[:, 2, 3].mean(); vz = np.gradient(WT[:, 1, 3]) * FPS_P
    vax = np.einsum("ij,ij->i", np.gradient(WT[:, :3, 3], axis=0) * FPS_P, WT[:, :3, 2])
    s = np.polyfit(vax, dz, 1); Dres[n] = dict(slope_ms=1e3 * float(s[0]), corr=float(np.corrcoef(vax, dz)[0, 1]), dz_std_mm=1e3 * float(dz.std()))
res["D"] = Dres
json.dump(res, open(f"{OUT}/an.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
np.savez_compressed(f"{OUT}/an.npz", **{k: np.asarray(v, float) for k, v in cur.items()})
print("analysis done")
