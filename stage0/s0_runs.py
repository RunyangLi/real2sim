"""Stage 0 simulation runs with the read-only hooks.
    python s0_runs.py verify      identity check on the GPU: production kernel twice vs hooked kernel (poke segment, drop segment)
    python s0_runs.py main        T1 (anchored) base and x0.75, T3 (anchored) base, drops base and x0.75, drop start-pose perturbations
All runs use the production mesh, contact settings and start rules of unified_run.py; x0.75 scales E (so E0 and E_inf) and keeps g_i, tau_i,
the substep and everything else.
"""
import os, sys, json, time, numpy as np
PH = os.path.expanduser("~/r2s_pokeflex/phys"); S0 = os.path.expanduser("~/r2s_pokeflex/stage0"); OUT = S0 + "/out"
sys.path.insert(0, PH); sys.path.insert(0, S0)
import drop_sim as DS, unified_sim as US, drop_data as DD, drop_eval as DE, s0_hooks as HK
from scipy.spatial.transform import Rotation as Rot
from poke_real import load_take
from poke_obj import split_by_force

E0, NU, TERMS = 63600.26, 0.1, [(0.3, 0.003), (0.3, 0.3)]
M = np.load(f"{PH}/takes/dice_mesh_u9.npz"); V, T, tri, H, RAD = M["V"], M["T"], M["tri"], M["H"], float(M["RAD"])
sim = US.UniSim(V, T, 0.140, device="cuda:0", tri=tri); DT = 0.4 * sim.dt_stable(E0, NU)
log = {"dt": DT, "runs": []}


def setup_take(n):
    """Exactly the start rules of unified_run.py (truncated first poke skipped, init_pose seed 0, lift to the table, axis sign, anchors)."""
    tk = load_take(f"{PH}/takes/FoamDice_T{n}.npz"); pts = np.load(f"{PH}/takes/FoamDice_T{n}_frames.npz")["pts"].astype(float)
    runs = split_by_force(tk["F"][:, 2]); pnum = list(range(1, len(runs) + 1))
    if runs[0][0] == 0 and (tk["F"][0, 2] - np.median(tk["F"][:, 2]) > 2.0 or tk["tip"][0, 2] < tk["top"][0] + 0.002):
        runs.pop(0); pnum.pop(0)
    f0, f1 = runs[0][0], runs[-1][1]
    R0, p0, rms0, _ = DD.init_pose(pts[f0], H, RAD); poses = [(R0, p0, rms0)]
    for i0, _ in runs[1:]:
        R, p, r_, _ = DD.fit_pose(pts[i0], H, RAD, poses[-1][0], poses[-1][1]); poses.append((R, p, r_))
    X0 = V @ R0.T + p0; lift = -float(X0[:, 2].min()); X0[:, 2] += lift
    ax = tk["axis"] * np.sign(tk["axis"][:, 2:3]); ax = ax / np.linalg.norm(ax, axis=1, keepdims=True)
    anchors = {i0 - f0: poses[p][:2] for p, (i0, _) in enumerate(runs) if p > 0}
    return dict(tk=tk, runs=runs, pnum=pnum, f0=f0, f1=f1, X0=X0, lift=lift, tips=tk["tip"][f0:f1 + 1], axes=ax[f0:f1 + 1], anchors=anchors, poses=poses)


def sim_poses(X, m, Vr):
    R = np.zeros((len(X), 3, 3)); c = np.zeros((len(X), 3)); V0 = Vr - (m[:, None] * Vr).sum(0) / m.sum()
    for k, x in enumerate(X.astype(float)):
        c[k] = (m[:, None] * x).sum(0) / m.sum(); A = ((x - c[k]) * m[:, None]).T @ V0
        U, _, Vt = np.linalg.svd(A); R[k] = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return R, c


mode = sys.argv[1]
if mode == "verify":
    s = setup_take(1); n = 12; out = {}
    a = sim.run_poke(E0, NU, TERMS, s["X0"], s["tips"][:n], s["axes"][:n], settle=0.2)
    b = sim.run_poke(E0, NU, TERMS, s["X0"], s["tips"][:n], s["axes"][:n], settle=0.2)
    c = HK.run_poke_rec(sim, E0, NU, TERMS, s["X0"], s["tips"][:n], s["axes"][:n], settle=0.2, hooked=True)
    out["poke"] = dict(frames=n, prod_vs_prod_X=float(np.abs(a["x"] - b["x"]).max()), prod_vs_prod_F=float(np.abs(a["F"] - b["F"]).max()),
                       prod_vs_hook_X=float(np.abs(a["x"] - c["x"]).max()), prod_vs_hook_F=float(np.abs(a["F"] - c["F"]).max()),
                       identical_X=bool(np.array_equal(a["x"], c["x"])), identical_F=bool(np.array_equal(a["F"], c["F"])), peakF=float(np.abs(a["F"]).max()))
    dp = DE.DropProblem(f"{PH}/takes/FoamDice_drops.npz", f"{PH}/takes/dice_mesh_u9.npz", f"{PH}/takes/drop_poses.npz", f"{PH}/takes/drop_flight.npz")
    ds = DS.DropSim(V, T, 0.140, device="cuda:0", tri=tri); st = dp.start[0]; n = 15
    kw = dict(z_floor=st["zf"], g_eff=dp.g_eff, kdrag=dp.k, dt=DT, wc=min(2e4, 0.9 / DT))
    a = ds.run(E0, NU, TERMS, 0.3, st["c"], st["R"], st["v"], st["w"], n, **kw); b = ds.run(E0, NU, TERMS, 0.3, st["c"], st["R"], st["v"], st["w"], n, **kw)
    c = HK.run_drop_rec(ds, E0, NU, TERMS, 0.3, st["c"], st["R"], st["v"], st["w"], n, **kw)
    out["drop"] = dict(frames=n, prod_vs_prod_X=float(np.abs(a["x"] - b["x"]).max()), prod_vs_hook_X=float(np.abs(a["x"] - c["x"]).max()),
                       identical_X=bool(np.array_equal(a["x"], c["x"])), identical_prod=bool(np.array_equal(a["x"], b["x"])))
    json.dump(out, open(f"{OUT}/verify.json", "w"), indent=1); print(json.dumps(out, indent=1))
elif mode == "main":
    for n, scales in ((1, (1.0, 0.75)), (3, (1.0,))):
        s = setup_take(n)
        for sc in scales:
            t0 = time.time()
            r = HK.run_poke_rec(sim, sc * E0, NU, TERMS, s["X0"], s["tips"], s["axes"], dt=DT, settle=0.2, anchors=s["anchors"])
            name = f"poke_T{n}_s{sc:g}"
            np.savez_compressed(f"{OUT}/{name}.npz", X=r["x"], F=r["F"], Ffloor=r["Ffloor"], rec=r["rec"], f0=s["f0"], runs=np.array(s["runs"]), pnum=np.array(s["pnum"]),
                                anchors=np.array([[k, a_[0], *a_[1]] for k, a_ in r["anchors"].items()]), lift=s["lift"], X0=s["X0"], tips=s["tips"])
            log["runs"].append(dict(name=name, sec=time.time() - t0, sub=r["sub"], dt=r["dt"])); print(name, "%.0f s" % (time.time() - t0), flush=True)
    dp = DE.DropProblem(f"{PH}/takes/FoamDice_drops.npz", f"{PH}/takes/dice_mesh_u9.npz", f"{PH}/takes/drop_poses.npz", f"{PH}/takes/drop_flight.npz")
    ds = DS.DropSim(V, T, 0.140, device="cuda:0", tri=tri); mn = ds.masses()
    for i in range(3):
        st = dp.start[i]; nf = dp.n_frames(i, full=True); kw = dict(z_floor=st["zf"], g_eff=dp.g_eff, kdrag=dp.k, dt=DT, wc=min(2e4, 0.9 / DT))
        runs = [("s1", 1.0, np.eye(3)), ("s0.75", 0.75, np.eye(3))] + [(f"p{ax}{sg:+d}", 1.0, Rot.from_rotvec(np.radians(2.0 * sg) * np.eye(3)[ax]).as_matrix()) for ax in (0, 1) for sg in (1, -1)]
        for tag, sc, dR in runs:
            t0 = time.time(); r = HK.run_drop_rec(ds, sc * E0, NU, TERMS, 0.3, st["c"], dR @ st["R"], st["v"], st["w"], nf, **kw)
            Rr, cc = sim_poses(r["x"], mn, V); name = f"drop{i}_{tag}"
            save = dict(R=Rr, c=cc, rec=r["rec"], sub=r["sub"], dt=r["dt"], M=r["M"], j0=st["j0"], zf=st["zf"], fn=r["fn"], t=r["t"], e_kin=r["e_kin"], e_el=r["e_el"])
            if tag in ("s1", "s0.75"):
                save["X"] = r["x"].astype(np.float32)
            np.savez_compressed(f"{OUT}/{name}.npz", **save)
            log["runs"].append(dict(name=name, sec=time.time() - t0, sub=r["sub"], dt=r["dt"])); print(name, "%.0f s" % (time.time() - t0), flush=True)
    json.dump(log, open(f"{OUT}/runs_log.json", "w"), indent=1)
print("done", mode)
