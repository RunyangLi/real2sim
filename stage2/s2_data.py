"""Stage 2A.5 data tasks (no new simulation except the D2 tilted-ground rerun in s2_runs.py). Development takes only; T6, T7 never opened.
(a) Speed correlation with force ratios at fixed depth fractions: measured / simulated force on the loading branch at 25, 50, 75 % of the
    poke's maximum depth (measured force aligned by D_hat: F_al(t) = F_raw(t - D_hat); simulation = the stage 0 anchored production run).
    Spearman correlations with loading speed, depth, order in the take; within-take analysis: (i) take-centred Spearman, (ii) fixed-effects
    (take intercepts) regression of log ratio on speed, depth, order, with a poke-level bootstrap within takes.
(b) Drop ground plane: normal of the floor from the dataset points (bottom face while the body rests, and the lowest points during contacts),
    against the gravity direction of a free 3D acceleration fitted to the flight parabola; angle in degrees. D1, D3 as controls.
Output: ~/r2s_pokeflex/stage2/out/data2a5.json
"""
import os, sys, json, numpy as np
PH = os.path.expanduser("~/r2s_pokeflex/phys"); S0 = os.path.expanduser("~/r2s_pokeflex/stage0"); S1 = os.path.expanduser("~/r2s_pokeflex/stage1")
S2 = os.path.expanduser("~/r2s_pokeflex/stage2"); OUT = S2 + "/out"; os.makedirs(OUT, exist_ok=True); sys.path.insert(0, PH)
from poke_real import load_take
from poke_obj import split_by_force
import drop_data as DD
from drop_eval import DropProblem
from scipy.stats import spearmanr, pearsonr
from scipy.optimize import least_squares

DEV = [1, 2, 3, 4, 5, 8]; FPS = 30.0; FRACS = (0.25, 0.5, 0.75)
DG = json.load(open(f"{S0}/out/data_diag.json")); A1 = json.load(open(f"{S1}/out/data1a.json")); DHAT = A1["1A1"]["D_hat_ms"] / 1e3
flip = {(r["take"], r["poke"]): r["flipped"] for r in A1["1A2"]["rows"]}
diag = {(r["take"], r["poke"]): r for r in DG["pokes"]}
ANC = f"{PH}/out/unified/anc_u9"
res = dict(note="ratio = measured (aligned by D_hat) / simulated (stage 0 anchored production run) force at a fixed fraction of the poke's maximum depth on loading",
           D_hat_ms=1e3 * DHAT)

# ------------------------------------------------------------------------------------------------------------------------------- (a)
rows = []
for n in DEV:
    tk = load_take(f"{PH}/takes/FoamDice_T{n}.npz"); pts = np.load(f"{PH}/takes/FoamDice_T{n}_frames.npz")["pts"].astype(float)
    Fr = tk["F"][:, 2]; nf = len(Fr); Z = np.load(f"{ANC}/take_T{n}.npz"); Fs_all = Z["F"][:, 2]; f0 = int(Z["f0"])
    runs = split_by_force(Fr); trunc = DG["takes"][str(n)]["truncated_first"]
    for p, (i0, i1) in enumerate(runs):
        if (p == 0 and trunc) or (n, p + 1) not in diag:
            continue
        fr = np.arange(i0, i1 + 1); z = tk["tip"][fr, 2]; kd = int(np.argmin(z)); xy = tk["tip"][i0 + kd, :2]
        rr = np.hypot(pts[i0][:, 0] - xy[0], pts[i0][:, 1] - xy[1]); s_rest = np.percentile(pts[i0][rr < 0.015, 2], 90)
        dep = 1e3 * (s_rest - z); pre = tk["F"][max(i0 - 3, 0):i0 + 2, 2].mean()
        Fm = np.interp(fr - DHAT * FPS, np.arange(nf), Fr) - pre; Fs = Fs_all[fr - f0]
        dmax = float(dep[:kd + 1].max()); row = dict(take=n, poke=p + 1, depth_mm=diag[(n, p + 1)]["depth_mm"], speed_mm_s=diag[(n, p + 1)]["load_speed_mm_s"],
                                                     order=p + 1, flipped=bool(flip.get((n, p + 1), False)), dmax_mm=dmax)
        for q in FRACS:
            target = q * dmax; L = np.arange(kd + 1); k = next((j for j in L[1:] if dep[j - 1] < target <= dep[j]), None)
            if k is None or dep[k] == dep[k - 1]:
                row[f"r{int(q * 100)}"] = np.nan; continue
            w = (target - dep[k - 1]) / (dep[k] - dep[k - 1]); fm = (1 - w) * Fm[k - 1] + w * Fm[k]; fs = (1 - w) * Fs[k - 1] + w * Fs[k]
            row[f"r{int(q * 100)}"] = float(fm / fs) if fs > 0.5 else np.nan; row[f"Fm{int(q * 100)}"] = float(fm); row[f"Fs{int(q * 100)}"] = float(fs)
        rows.append(row)
res["a_rows"] = rows


def corr_block(sel, tag):
    out = dict(n=len(sel))
    for q in FRACS:
        key = f"r{int(q * 100)}"; ok = [r for r in sel if np.isfinite(r[key])]; y = np.array([r[key] for r in ok]); blk = dict(n=len(ok), median=float(np.median(y)), sd=float(np.std(y)))
        for v in ("speed_mm_s", "depth_mm", "order"):
            x = np.array([r[v] for r in ok]); rho, pv = spearmanr(x, y); blk[f"rho_{v}"] = [float(rho), float(pv)]
        # within take: centre x and y by take (ranks would mix takes), Spearman of the centred values
        tk_ = np.array([r["take"] for r in ok]); yc = y.copy(); ly = np.log(y)
        for v in ("speed_mm_s", "depth_mm", "order"):
            x = np.array([r[v] for r in ok], float); xc = x.copy(); yc = ly.copy()
            for t in np.unique(tk_):
                m = tk_ == t; xc[m] -= x[m].mean(); yc[m] -= ly[m].mean()
            rho, pv = spearmanr(xc, yc); blk[f"within_take_rho_{v}"] = [float(rho), float(pv)]
        # fixed effects: log ratio = take intercept + b_s * speed + b_d * depth + b_o * order (speed per 100 mm/s, depth per 10 mm)
        X = np.c_[[[r["speed_mm_s"] / 100.0, r["depth_mm"] / 10.0, r["order"]] for r in ok], (tk_[:, None] == np.unique(tk_)[None, :]).astype(float)]
        c, *_ = np.linalg.lstsq(X, ly, rcond=None); rs = ly - X @ c
        rng = np.random.default_rng(0); bs = []
        for _ in range(2000):                                                            # resample pokes within each take
            idx = np.concatenate([rng.choice(np.where(tk_ == t)[0], (tk_ == t).sum()) for t in np.unique(tk_)])
            cb, *_ = np.linalg.lstsq(X[idx], ly[idx], rcond=None); bs.append(cb[:3])
        bs = np.array(bs)
        blk["fixed_effects"] = dict(coef_speed_per100=float(c[0]), coef_depth_per10mm=float(c[1]), coef_order=float(c[2]),
                                    ci95_speed=np.percentile(bs[:, 0], [2.5, 97.5]).tolist(), ci95_depth=np.percentile(bs[:, 1], [2.5, 97.5]).tolist(),
                                    ci95_order=np.percentile(bs[:, 2], [2.5, 97.5]).tolist(), resid_sd=float(np.std(rs)),
                                    R2_within=float(1 - np.var(rs) / np.var(ly - X[:, 3:] @ np.linalg.lstsq(X[:, 3:], ly, rcond=None)[0])))
        out[key] = blk
    return out


keep = [r for r in rows if not r["flipped"]]
res["a"] = dict(all_unflipped=corr_block(keep, "all"), without_T8=corr_block([r for r in keep if r["take"] != 8], "noT8"))
for q in FRACS:
    b = res["a"]["all_unflipped"][f"r{int(q * 100)}"]
    print("(a) %d%%: n %d median %.3f | rho speed %.2f (p %.3f) depth %.2f order %.2f | within-take speed %.2f (p %.3f) | FE speed %.3f %s" % (
        100 * q, b["n"], b["median"], *b["rho_speed_mm_s"], b["rho_depth_mm"][0], b["rho_order"][0], *b["within_take_rho_speed_mm_s"],
        b["fixed_effects"]["coef_speed_per100"], np.round(b["fixed_effects"]["ci95_speed"], 3)), flush=True)

# ------------------------------------------------------------------------------------------------------------------------------- (b)
dp = DropProblem(f"{PH}/takes/FoamDice_drops.npz", f"{PH}/takes/dice_mesh_u9.npz", f"{PH}/takes/drop_poses.npz", f"{PH}/takes/drop_flight.npz")
FL = np.load(f"{PH}/takes/drop_flight.npz"); H, RAD = dp.H.astype(float), dp.RAD; G, K = dp.g_eff, dp.k
B = {}


def plane_fit(P):
    c = P.mean(0); _, s, vt = np.linalg.svd(P - c); nrm = vt[2] * np.sign(vt[2][2]); return nrm, c, float(np.sqrt(s[2] ** 2 / len(P)))


def tilt_deg(nrm, ref):
    return float(np.degrees(np.arccos(np.clip(abs(nrm @ ref) / np.linalg.norm(nrm) / np.linalg.norm(ref), -1, 1))))


for i in range(3):
    d = dp.drops[i]; P = d["pts"]; nv = d["nv"]; Pz = dp.poses[i]; R, t = Pz["R"], Pz["t"]; low = DD.low_point(R, t, H, RAD) - dp.start[i]["zf"]; nfr = len(t)
    frames = [P[j][:nv[j]] if P.ndim == 3 else P[j] for j in range(nfr)]
    # gravity: free 3D acceleration (with the fitted drag k |v| v) on every flight segment of this drop, shared g vector
    segs = [(int(m[1]), int(m[2])) for m in FL["meta"] if int(m[0]) == i]

    def sim_seg(x, a, b):
        g = x[:3]; p = x[3:6].copy(); v = x[6:9].copy(); out = [p.copy()]; h = 1.0 / 60.0 / 20
        for _ in range(b - a):
            for _ in range(20):
                v = v + h * (g - K * np.linalg.norm(v) * v); p = p + h * v
            out.append(p.copy())
        return np.array(out)

    x0 = [0, 0, -G]
    for a, b in segs:
        x0 += list(t[a]) + list((t[min(a + 1, b)] - t[a]) * 60.0)
    x0 = np.array(x0, float)

    def resid(x):
        r = []
        for s_, (a, b) in enumerate(segs):
            xs = np.r_[x[:3], x[3 + 6 * s_:9 + 6 * s_]]; r.append((sim_seg(xs, a, b) - t[a:b + 1]).ravel())
        return np.concatenate(r)

    fit = least_squares(resid, x0); gv = fit.x[:3]; J = fit.jac; cov = np.linalg.pinv(J.T @ J) * (fit.fun @ fit.fun) / max(len(fit.fun) - len(fit.x), 1)
    gdir = -gv / np.linalg.norm(gv); g_ang = tilt_deg(gdir, np.array([0, 0, 1.0]))
    # gravity tilt uncertainty: propagate the covariance of g to the angle (small angle: |g_h| / |g|)
    gh_sd = float(np.degrees(np.sqrt(cov[0, 0] + cov[1, 1]) / np.linalg.norm(gv)))
    # floor points: every contact episode (frames with the pose low point below 5 mm), the frame of deepest contact; its lowest sampled point
    # (x, y) with the height of the lowest mesh vertex of that frame (zlow, all vertices) and of the lowest sampled point
    ep = []; on = [j for j in range(nfr) if low[j] < 0.005]
    for j in on:
        if ep and j - ep[-1][-1] <= 2:
            ep[-1].append(j)
        else:
            ep.append([j])
    fpts = []
    for e in ep:
        j = min(e, key=lambda q: low[q]); f_ = frames[j]; k = int(np.argmin(f_[:, 2]))
        fpts.append(dict(frame=int(j), x=float(f_[k, 0]), y=float(f_[k, 1]), z_sample=float(f_[k, 2]), z_vertex=float(d["zlow"][j]), low_pose_mm=1e3 * float(low[j])))
    blk = dict(flight_segments=segs, g_vec=gv.tolist(), g_dir=gdir.tolist(), g_mag=float(np.linalg.norm(gv)), g_tilt_from_z_deg=g_ang, g_tilt_sd_deg=gh_sd,
               flight_rms_mm=1e3 * float(np.sqrt(np.mean(fit.fun ** 2))), floor_points=fpts, zf_mm=1e3 * dp.start[i]["zf"])
    if len(fpts) >= 2:                                                               # slope between the impacts of this drop
        a_, b_ = fpts[0], fpts[1]; dh = np.hypot(b_["x"] - a_["x"], b_["y"] - a_["y"]); e_ = np.array([b_["x"] - a_["x"], b_["y"] - a_["y"]]) / max(dh, 1e-9)
        for zk in ("z_vertex", "z_sample"):
            sl = (b_[zk] - a_[zk]) / dh; blk[f"two_impact_slope_deg_{zk}"] = float(np.degrees(np.arctan(sl)))
        blk["two_impact_dist_mm"] = 1e3 * float(dh)
        blk["gravity_tilt_along_impacts_deg"] = float(np.degrees(np.arctan((gdir[:2] @ e_) / gdir[2])))   # floor normal along -g would tilt the floor by this
    B[f"D{i + 1}"] = blk
    print("(b) D%d: g tilt %.2f +- %.2f deg (|g| %.3f) dir %s | floor points %s | two-impact slope %s deg (gravity along %s)" % (
        i + 1, g_ang, gh_sd, np.linalg.norm(gv), np.round(gdir, 4), [(p["frame"], round(1e3 * p["x"]), round(1e3 * p["y"]), round(1e3 * p["z_vertex"], 2)) for p in fpts],
        blk.get("two_impact_slope_deg_z_vertex"), blk.get("gravity_tilt_along_impacts_deg")), flush=True)
# all impacts of all drops in one plane (the drops share one capture frame); angle to the mean gravity direction of the three flight fits
allp = [(p["x"], p["y"], p["z_vertex"]) for b in B.values() for p in b["floor_points"]]; alls = [(p["x"], p["y"], p["z_sample"]) for b in B.values() for p in b["floor_points"]]
gm = np.mean([b["g_dir"] for b in B.values()], 0); gm /= np.linalg.norm(gm); C = {}
for tag, P_ in (("z_vertex", np.array(allp)), ("z_sample", np.array(alls))):
    A_ = np.c_[P_[:, 0], P_[:, 1], np.ones(len(P_))]; cf, *_ = np.linalg.lstsq(A_, P_[:, 2], rcond=None); rs = P_[:, 2] - A_ @ cf
    nrm = np.array([-cf[0], -cf[1], 1.0]); nrm /= np.linalg.norm(nrm)
    C[tag] = dict(n_points=len(P_), normal=nrm.tolist(), tilt_from_z_deg=tilt_deg(nrm, np.array([0, 0, 1.0])), resid_rms_mm=1e3 * float(np.sqrt(np.mean(rs ** 2))),
                  resid_max_mm=1e3 * float(np.abs(rs).max()), angle_to_mean_gravity_deg=tilt_deg(nrm, gm),
                  angle_to_gravity_per_drop_deg={k_: tilt_deg(nrm, np.array(b["g_dir"])) for k_, b in B.items()},
                  span_mm=[1e3 * float(np.ptp(P_[:, 0])), 1e3 * float(np.ptp(P_[:, 1]))])
B["combined_plane"] = C; B["gravity_mean_dir"] = gm.tolist(); B["gravity_spread_deg"] = float(max(tilt_deg(np.array(b["g_dir"]), gm) for k_, b in B.items() if k_.startswith("D")))
for i in range(3):
    B[f"D{i + 1}"]["angle_floor_gravity_deg"] = C["z_vertex"]["angle_to_gravity_per_drop_deg"][f"D{i + 1}"]
    B[f"D{i + 1}"]["floor_normal_used"] = C["z_vertex"]["normal"]
print("(b) combined plane:", {t: (round(c["tilt_from_z_deg"], 2), round(c["resid_rms_mm"], 2), round(c["angle_to_mean_gravity_deg"], 2)) for t, c in C.items()}, "g spread %.2f deg" % B["gravity_spread_deg"], flush=True)
res["b"] = B
res["b"]["D2_rerun_needed"] = bool(B["D2"]["angle_floor_gravity_deg"] is not None and B["D2"]["angle_floor_gravity_deg"] > 0.5)
json.dump(res, open(f"{OUT}/data2a5.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))
print("2A.5 done; D2 rerun needed:", res["b"]["D2_rerun_needed"])
