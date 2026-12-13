"""Unified replay of the FoamDice data with one simulator: the same rounded tet mesh, the same explicit FEM and the same material law
(neo-Hookean with relaxation in the stress) for the pokes (stick + table + gravity; the body is free to slide and tip) and for the drops.

    python unified_run.py --mesh takes/dice_mesh_u9.npz --takes 1 2 3 --drops 0 1 2 --out out/unified/u9
"""
import os, json, time, argparse, numpy as np
from scipy.spatial import cKDTree
import drop_sim as DS, unified_sim as US, drop_data as DD
from poke_real import load_take
from poke_obj import split_by_force

ap = argparse.ArgumentParser()
ap.add_argument("--mesh", required=True); ap.add_argument("--takes", type=int, nargs="*", default=[1]); ap.add_argument("--drops", type=int, nargs="*", default=[])
ap.add_argument("--out", required=True); ap.add_argument("--E", type=float, default=63600.26); ap.add_argument("--nu", type=float, default=0.1)
ap.add_argument("--terms", default="[[0.3,0.003],[0.0,0.03],[0.3,0.3]]"); ap.add_argument("--mu_s", type=float, default=0.5); ap.add_argument("--mu_side", type=float, default=0.0)
ap.add_argument("--mu_f", type=float, default=0.3); ap.add_argument("--rad", type=float, default=0.010); ap.add_argument("--len", type=float, default=0.19)
ap.add_argument("--wc", type=float, default=2.0e4); ap.add_argument("--settle", type=float, default=0.2); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--anchor", type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
terms = [tuple(t) for t in json.loads(a.terms) if t[0] > 0]
M = np.load(a.mesh); V, T, tri, H, RAD = M["V"], M["T"], M["tri"], M["H"], float(M["RAD"])
sim = US.UniSim(V, T, 0.140, device=a.device, tri=tri)
surf = np.unique(tri); edg = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]]), 1), axis=0)
det0 = np.linalg.det(V[T[:, 1:]] - V[T[:, :1]])
nan = float("nan")


def samples(X):
    return np.concatenate([X[surf], X[tri].mean(1), 0.5 * (X[edg[:, 0]] + X[edg[:, 1]])])


def min_j(X):
    return float((np.linalg.det(X[T[:, 1:]] - X[T[:, :1]]) / det0).min())


def rigid(X):
    m = sim.m; c = (m[:, None] * X).sum(0) / m.sum(); A = ((X - c) * m[:, None]).T @ (V - sim.com); U, _, Vt = np.linalg.svd(A)
    return U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt, c


def yaw(R):
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def rms(x):
    x = np.asarray(x, float); return float(np.sqrt(np.mean(x**2))) if x.size else nan


out = dict(args=vars(a), mesh=dict(nodes=len(V), tets=len(T), tris=len(tri), dt=0.4 * sim.dt_stable(a.E, a.nu)), takes={}, drops={})
print("mesh %s: %d nodes, %d tets | E %.0f Pa nu %g terms %s | stable step %.2e s" % (a.mesh, len(V), len(T), a.E, a.nu, terms, out["mesh"]["dt"]), flush=True)
for n in a.takes:
    tt0 = time.time()
    tk = load_take(f"takes/FoamDice_T{n}.npz"); pts = np.load(f"takes/FoamDice_T{n}_frames.npz")["pts"].astype(float)
    tf = f"takes/FoamDice_T{n}_tracks.npz"; trk = dict(np.load(tf)) if os.path.exists(tf) else None
    runs = split_by_force(tk["F"][:, 2]); pnum = list(range(1, len(runs) + 1)); skipped = []
    if runs[0][0] == 0 and (tk["F"][0, 2] - np.median(tk["F"][:, 2]) > 2.0 or tk["tip"][0, 2] < tk["top"][0] + 0.002):
        skipped = [runs.pop(0)]; pnum.pop(0)                         # the take starts during this poke: no rest frame, no baseline
    f0, f1 = runs[0][0], runs[-1][1]
    R0, p0, rms0, _ = DD.init_pose(pts[f0], H, RAD); poses = [(R0, p0, rms0)]
    for i0, _ in runs[1:]:
        R, p, r_, _ = DD.fit_pose(pts[i0], H, RAD, poses[-1][0], poses[-1][1]); poses.append((R, p, r_))
    X0 = V @ R0.T + p0; lift = -float(X0[:, 2].min()); X0[:, 2] += lift
    ax = tk["axis"] * np.sign(tk["axis"][:, 2:3]); ax = ax / np.linalg.norm(ax, axis=1, keepdims=True); tips = tk["tip"][f0 : f1 + 1]
    q = X0 - tips[0]; h = q @ ax[f0]; dd_ = np.linalg.norm(q - h[:, None] * ax[f0], axis=1); clear = float(-h[dd_ < a.rad].max()) if (dd_ < a.rad).any() else nan
    r = sim.run_poke(a.E, a.nu, terms, X0, tips, ax[f0 : f1 + 1], rad=a.rad, length=a.len, mu_s=a.mu_s, mu_side=a.mu_side, mu_f=a.mu_f, wc=a.wc, settle=a.settle,
                     anchors={i0 - f0: poses[p][:2] for p, (i0, _) in enumerate(runs) if p > 0} if a.anchor else None)
    X = r["x"].astype(float); Fs = r["F"]; Rs0, cs0 = rigid(X[0]); res = []
    for p, (i0, i1) in enumerate(runs):
        k0 = i0 - f0
        Fm = tk["F"][i0 : i1 + 1] - tk["F"][max(i0 - 3, 0) : i0 + 2].mean(0); Fp = Fs[k0 : k0 + i1 - i0 + 1]
        S, trees, dd, te, tn = {}, {}, [], [], []
        for i in range(i0, i1 + 1):
            S[i] = samples(X[i - f0]); trees[i] = cKDTree(S[i]); tip = tk["tip"][i]; Pd = pts[i]
            m = (np.hypot(Pd[:, 0] - tip[0], Pd[:, 1] - tip[1]) > 0.03) & (Pd[:, 2] > 0.008); dd.append(trees[i].query(Pd[m])[0])
            if trk is not None:
                rr = int(trk["ref"][i])
                if i0 <= rr < i:
                    Pr = trk["Pref"][i].astype(float); Pt = trk["Pt"][i].astype(float)
                    m = (np.hypot(Pt[:, 0] - tip[0], Pt[:, 1] - tip[1]) > 0.03) & (Pr[:, 2] > 0.008); qq = trees[rr].query(Pr[m])[1]
                    te.append(np.linalg.norm((S[i][qq] - S[rr][qq]) - (Pt[m] - Pr[m]), axis=1)); tn.append(np.linalg.norm(Pt[m] - Pr[m], axis=1))
        kd = i0 + int(np.argmin(tk["tip"][i0 : i1 + 1, 2])); tip = tk["tip"][kd]; Pd = pts[kd]; Sd = S[kd]
        ro = np.hypot(Pd[:, 0] - tip[0], Pd[:, 1] - tip[1]); rs = np.hypot(Sd[:, 0] - tip[0], Sd[:, 1] - tip[1]); prof = []
        for lo, hi in ((0.015, 0.03), (0.03, 0.045), (0.045, 0.06), (0.06, 0.08)):
            mo = (ro >= lo) & (ro < hi) & (Pd[:, 2] > 0.06); ms = (rs >= lo) & (rs < hi) & (Sd[:, 2] > 0.06)
            prof.append([round(1e3 * float(np.percentile(Pd[mo, 2], 90)), 1) if mo.sum() > 3 else nan, round(1e3 * float(np.percentile(Sd[ms, 2], 99)), 1) if ms.sum() > 3 else nan])
        Rs, cs = rigid(X[k0]); dD = poses[p][1] - p0; dS = cs - cs0
        res.append(dict(poke=pnum[p], frames=[int(i0), int(i1)], rF=rms(np.linalg.norm(Fp - Fm, axis=1)), rFz=rms(Fp[:, 2] - Fm[:, 2]),
                        peak_meas=float(Fm[:, 2].max()), peak_sim=float(Fp[:, 2].max()), peak_err_pct=float(100.0 * (Fp[:, 2].max() / Fm[:, 2].max() - 1.0)),
                        rS=1e3 * rms(np.concatenate(dd)), rT=1e3 * rms(np.concatenate(te)) if te else nan, obs_motion=1e3 * float(np.concatenate(tn).mean()) if tn else nan,
                        tip_z_min=1e3 * float(tip[2]), top_rest=1e3 * float(X[k0][:, 2].max()), profile=prof,
                        minJ=min(min_j(X[i - f0]) for i in range(i0, i1 + 1)),
                        drift_data=1e3 * float(np.linalg.norm(dD)), drift_sim=1e3 * float(np.linalg.norm(dS)), drift_err=1e3 * float(np.linalg.norm(dD - dS)),
                        yaw_data=yaw(poses[p][0] @ R0.T), yaw_sim=yaw(Rs @ Rs0.T), pose_fit_rms=1e3 * poses[p][2]))
    sur = np.unique(tri)
    np.savez_compressed(f"{a.out}/take_T{n}.npz", F=Fs, Ffloor=r["Ffloor"], f0=f0, runs=np.array(runs), Xs=X[:, sur].astype(np.float32), surf=sur, tri=tri,
                        R0=R0, p0=p0, lift=lift)
    out["takes"][n] = dict(f0=int(f0), f1=int(f1), skipped=[[int(u), int(w)] for u, w in skipped], n_frames=len(tk["F"]), pose_rms_mm=1e3 * rms0, lift_mm=1e3 * lift, stick_clear_mm=1e3 * clear,
                           substeps=int(r["sub"]), sec=time.time() - tt0, pokes=res)
    print("T%d: frames %d..%d of %d, %d pokes (skipped %s), start pose fit rms %.1f mm, stick clearance %.1f mm, %d substeps/frame, %.0f s" % (
        n, f0, f1, len(tk["F"]), len(runs), skipped, 1e3 * rms0, 1e3 * clear, r["sub"], time.time() - tt0), flush=True)
    for d in res:
        print("  poke %d: peak meas %5.1f sim %5.1f N (%+5.1f%%) | rFz %4.1f rF %4.1f N | rS %4.1f rT %4.1f mm | profile %s | minJ %.2f | drift data %.1f sim %.1f err %.1f mm, yaw %.1f/%.1f deg" % (
            d["poke"], d["peak_meas"], d["peak_sim"], d["peak_err_pct"], d["rFz"], d["rF"], d["rS"], d["rT"], d["profile"], d["minJ"],
            d["drift_data"], d["drift_sim"], d["drift_err"], d["yaw_data"], d["yaw_sim"]), flush=True)
    json.dump(out, open(f"{a.out}/summary.json", "w"), indent=1)

if a.drops:
    import drop_eval as DE
    dp = DE.DropProblem("takes/FoamDice_drops.npz", a.mesh, "takes/drop_poses.npz", "takes/drop_flight.npz")
    dsim = DS.DropSim(V, T, 0.140, device=a.device, tri=tri)
    for i in a.drops:
        tt0 = time.time(); st = dp.start[i]; nf = dp.n_frames(i, full=True); dt = 0.4 * dsim.dt_stable(a.E, a.nu)
        r = dsim.run(a.E, a.nu, terms, a.mu_f, st["c"], st["R"], st["v"], st["w"], nf, z_floor=st["zf"], g_eff=dp.g_eff, kdrag=dp.k, dt=dt, wc=min(a.wc, 0.9 / dt))
        X = r["x"]; m = dsim.m; com = (X * m[None, :, None]).sum(1) / m.sum(); j0 = st["j0"]; ne = dp.end[i] - j0 + 1
        zo = dp.poses[i]["t"][j0 : j0 + nf, 2]; zs = com[: len(zo), 2]
        dist = dp.distances(i, X); so = dp.summary(i); ss = dp.summary(i, X)
        d = dict(rH=1e3 * rms(zs[1:ne] - zo[1:ne]), rH_full=1e3 * rms(zs[1:] - zo[1:]), rD=1e3 * rms(dist[1:ne]), apex_err=1e3 * float(zs[ne // 2 :].max() - zo[ne // 2 :].max()),
                 obs={k: so.get(k) for k in ("vz_out", "vh_out", "spin_out")}, sim={k: ss.get(k) for k in ("vz_out", "vh_out", "spin_out")},
                 minJ=min(min_j(x) for x in X), sec=time.time() - tt0)
        out["drops"][i] = d
        np.savez_compressed(f"{a.out}/drop_{i}.npz", com=com, zo=zo, dist=dist, Xs=X[:, surf].astype(np.float32))
        print("drop %d: centre height rms %.1f mm (to 2nd impact), %.1f mm (all %d frames) | surface rms %.1f mm | out vz %.2f/%.2f vh %.2f/%.2f spin %.1f/%.1f (data/sim) | minJ %.2f | %.0f s" % (
            i + 1, d["rH"], d["rH_full"], nf, d["rD"], so.get("vz_out", nan), ss.get("vz_out", nan), so.get("vh_out", nan), ss.get("vh_out", nan),
            so.get("spin_out", nan), ss.get("spin_out", nan), d["minJ"], d["sec"]), flush=True)
        json.dump(out, open(f"{a.out}/summary.json", "w"), indent=1)
print("saved", a.out)
