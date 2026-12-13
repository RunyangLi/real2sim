"""agent0 scenario builder. python a0_scen.py
Truth: g5 9 mm + M1, takes 1, 2, 3 (T3 up to the end of poke 4), continuous, no anchoring. Real data read here: stick trajectory, start pose (setup4), force of the frames
without contact. Writes scenarios/secret/ (truth, seeds, embedded errors; read only by a0_score.py) and scenarios/{A,B,C}/{L0,L1}/ observations in the format of
phys/takes (FoamDice_T{n}.npz, FoamDice_T{n}_frames.npz) plus scenarios/{A,B,C}/public.json."""
import os, sys, json, numpy as np
from a0_common import *
import a0_geom as G
_argv = sys.argv; sys.argv = ["s5_runs.py", "none"]; sys.path[:0] = [HOME + "/stage5"]
import s5_runs as S5
sys.argv = _argv
R4 = S5.R4; R = S5.R; SEC = SCEN + "/secret"; os.makedirs(SEC, exist_ok=True); TAKES = (1, 2, 3); NP = 3000
M1 = {k: v for k, v in json.load(open(f"{HOME}/stage5/out/spec_b5L9.json"))["cands"][0].items() if k != "tag"}; CAND = ("hmu", "ha", "hh", "hs", "g1")
Pm = np.asarray(R.load_take.__globals__["P"], float); assert np.allclose(Pm @ Pm.T, np.eye(3))

# sigma_F: frames without contact of the real takes (force only)
sf = {}
for n in (1, 2, 3, 4, 5, 8):
    tk = R.load_take(f"{R4.PH}/takes/FoamDice_T{n}.npz"); F = tk["F"]; m = np.ones(len(F), bool)
    for i0, i1 in R.split_by_force(F[:, 2]):
        m[max(i0 - 5, 0):i1 + 6] = False
    sf[n] = dict(frames=int(m.sum()), std_z=float(F[m, 2].std()) if m.sum() > 1 else None, F=F[m, 2].tolist())
pool = np.concatenate([np.array(sf[n]["F"]) - np.mean(sf[n]["F"]) for n in (1, 2)]); SIG_F = float(np.sqrt((pool ** 2).sum() / (len(pool) - 2)))
jdump(dict(sigma_F=SIG_F, per_take={n: {k: v for k, v in d.items() if k != "F"} for n, d in sf.items()}), SCEN + "/sigF.json"); print("sigma_F", SIG_F)

# truth forwards
V, T, tri, H, RAD = S5.mesh("g5"); jobs = []; setup = {}
for n in TAKES:
    s = R4.setup4(n, "g5"); f0 = s["f0"]; runs = [r_ for r_, p in zip(s["runs"], s["pnum"]) if (n, p) not in R4.EXCL]; nf = min(len(s["tips"]), runs[-1][1] - f0 + 7)
    tips, axes = s["tips"][:nf], s["axes"][:nf]; np.savez(f"{SEC}/traj_T{n}.npz", tips=tips, axes=axes); R0, p0 = s["poses"][0][:2]; t0 = np.asarray(p0, float) + np.array([0, 0, s["lift"]])
    setup[n] = dict(R=np.asarray(R0), t=t0, nf=nf, zf=float(s["zf"]), runs=[[a - f0, b - f0] for a, b in runs]); jobs.append(make_job(n, V, M1, R0, t0, f"{SEC}/traj_T{n}.npz", zf=s["zf"]))
res = run_forwards(jobs, "truth"); surf = np.unique(tri); loc = -np.ones(len(V), int); loc[surf] = np.arange(len(surf)); tl = loc[tri]


def sample(Xs, tip, ax, rng, zf):
    """3000 points on the deformed surface (area weighted), minus the support face (< 2 mm above the table) and the neighbourhood of the stick."""
    A = 0.5 * np.linalg.norm(np.cross(Xs[tl[:, 1]] - Xs[tl[:, 0]], Xs[tl[:, 2]] - Xs[tl[:, 0]]), axis=1); up = ax if ax[2] > 0 else -ax; out = []; n = 0
    while n < NP:
        i = rng.choice(len(tl), 6000, p=A / A.sum()); u = rng.random((6000, 2)); m = u.sum(1) > 1; u[m] = 1 - u[m]
        p = Xs[tl[i, 0]] + u[:, 0:1] * (Xs[tl[i, 1]] - Xs[tl[i, 0]]) + u[:, 1:2] * (Xs[tl[i, 2]] - Xs[tl[i, 0]]); a = (p - tip) @ up; perp = np.linalg.norm(p - tip - a[:, None] * up, axis=1)
        p = p[(p[:, 2] > zf + 0.002) & ~((perp < 0.015) & (a > -0.015))]; out.append(p); n += len(p)
    return np.concatenate(out)[:NP]


def write_take(d, n, tips, axes, F, pts):
    """Files in the layout of phys/takes; checked with the project's own reader."""
    nf = len(tips); WT = np.tile(np.eye(4, dtype=np.float32), (nf, 1, 1)); WT[:, :3, 3] = tips @ Pm; WT[:, :3, 2] = axes @ Pm; F6 = np.zeros((nf, 6), np.float32); F6[:, :3] = F @ Pm
    np.savez_compressed(f"{d}/FoamDice_T{n}.npz", F=F6, WT=WT, hull=np.zeros((3, 3), np.float32), ext=np.zeros((nf, 9), np.float32), nv=np.int64(0))
    np.savez_compressed(f"{d}/FoamDice_T{n}_frames.npz", pts=pts.astype(np.float32)); tk = R.load_take(f"{d}/FoamDice_T{n}.npz")
    assert np.abs(tk["tip"] - tips).max() < 1e-6 and np.abs(tk["F"] - F).max() < 1e-4 and np.abs(tk["axis"] - axes).max() < 1e-6


np.savez(SCEN + "/topology.npz", T=T, tri=tri); init = {}
for sc, seed in (("A", 11), ("C", 13)):
    rg = np.random.default_rng(20261209 + seed); f = 1.0 + rg.uniform(0.2, 0.4, len(CAND)) * rg.choice([-1.0, 1.0], len(CAND)); init[sc] = {k: float(M1[k] * f[i]) for i, k in enumerate(CAND)}
init["B"] = dict(init["A"]); rod_sign = float(np.random.default_rng(20261209 + 17).choice([-1.0, 1.0])); Vd = np.load(f"{HOME}/joint0/out/mesh_dist.npz")["V"]
for sc in ("A", "B", "C"):
    for lev in ("L0", "L1"):
        d = f"{SCEN}/{sc}/{lev}"; os.makedirs(d, exist_ok=True)
        for k, n in enumerate(TAKES):
            Z = res[k]; tr = np.load(f"{SEC}/traj_T{n}.npz"); tips, axes = tr["tips"], tr["axes"]; rng = np.random.default_rng(1000 * n + (1 if lev == "L1" else 0))   # same noise for A, B, C
            pts = np.stack([sample(Z["Xs"][j].astype(float), tips[j], axes[j], rng, setup[n]["zf"]) for j in range(len(tips))]); F = Z["F"].copy()
            if lev == "L1":
                pts = pts + rng.normal(0, SIG_S, pts.shape); F = F + rng.normal(0, SIG_F, F.shape)
            write_take(d, n, tips + (0.002 * rod_sign * axes if sc == "B" else 0.0), axes, F, pts)
    mesh0 = Vd if sc in ("A", "B") else V; np.save(f"{SCEN}/{sc}/mesh_init.npy", mesh0)
    jdump(dict(scenario=sc, takes_fit=[1, 2], take_holdout=3, mesh_init=f"{SCEN}/{sc}/mesh_init.npy", topology=SCEN + "/topology.npz", mat_init=dict({k: M1[k] for k in M1 if k not in CAND}, **init[sc]),
               candidates=list(CAND), z_floor=0.0, mass=MASS, rod=dict(radius=0.010, length=0.19), sigma_s=SIG_S, sigma_F=SIG_F, P=Pm,
               start_pose={n: dict(R=setup[n]["R"], t=setup[n]["t"]) for n in TAKES}), f"{SCEN}/{sc}/public.json")
jdump(dict(mat_truth=M1, mesh_truth=f"{HOME}/stage5/out/mesh_g5.npz", mat_init=init, rod_shift_B_m=0.002 * rod_sign, setup=setup, truth_runs=[job_key(j) for j in jobs],
           truth_stats=[dict(take=n, wall=float(res[k]["wall"]), failed=int(res[k]["failed"]), peak=float(res[k]["F"][:, 2].max()), jmin=float(res[k]["jmin"])) for k, n in enumerate(TAKES)]), SEC + "/truth.json")
print("scenarios written", {n: setup[n]["nf"] for n in TAKES}, [float(r_["wall"]) for r_ in res])
