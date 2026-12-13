"""Video data for the 12-04 joint geometry + physics identification (MPM + CMA-ES best x): re-run pokes 2 and 3 of FoamDice T1 with
the best x at 3x the frame rate (same time step, same piecewise-linear stick path), save the stick-axis section of the particles at every
fine frame and the measured section at every data frame. Imports phys/cmaes_dice.py and phys/mpm_sim.py; changes no file there."""
import argparse, sys, os, time, numpy as np
sys.path.insert(0, os.path.expanduser("~/r2s_pokeflex/phys"))
import cmaes_dice as C
ap = argparse.ArgumentParser()
ap.add_argument("take"); ap.add_argument("--model_glb", default=None); ap.add_argument("--frames", required=True)
ap.add_argument("--x", default="1.227,0.296,0.35,0.074"); ap.add_argument("--pokes", default="2,3")
ap.add_argument("--voxel", type=float, default=0.005); ap.add_argument("--ppc", type=int, default=2)
ap.add_argument("--substeps", type=int, default=30); ap.add_argument("--iters", type=int, default=100); ap.add_argument("--mass_scale", type=float, default=30.0)
ap.add_argument("--E0", type=float, default=37000.0); ap.add_argument("--Eb", type=float, default=27841.524); ap.add_argument("--mass", type=float, default=0.140)
ap.add_argument("--device", default=None); ap.add_argument("--up", type=int, default=3); ap.add_argument("--out", default="out/vid_joint")
ap.add_argument("--fit", default="1,2"); ap.add_argument("--val", default="3,4")
a = ap.parse_args()
pr = C.Problem(a); g, nu, mu, tau = [float(v) for v in a.x.split(",")]; u = a.up
print("particles", len(pr.P0), "| model height", round(1e3 * pr.h0, 1), "mm | x", a.x, flush=True)
for p in [int(v) for v in a.pokes.split(",")]:
    t0 = time.time(); i0, i1 = pr.runs[p - 1]; tip = pr.tk["tip"][i0 : i1 + 1]; Fm = pr.tk["F"][i0 : i1 + 1] - pr.tk["F"][max(i0 - 3, 0) : i0 + 2].mean(0)
    K = len(tip); s = np.linspace(0, K - 1, (K - 1) * u + 1); tipf = np.stack([np.interp(s, np.arange(K), tip[:, j]) for j in range(3)], 1)
    r = pr.M.simulate_poke_mpm((pr.P0 - pr.c0) * g + pr.c0, pr.sp0 * g, pr.surf, pr.bottom, a.E0, nu, tipf, 0.010, mass=a.mass, voxel=a.voxel,
                               friction=mu, damping=tau, fps=30 * u, substeps=a.substeps // u, settle_frames=2 * u, iters=a.iters, tol=1e-6,
                               device=pr.dev, solver="gs", surf_offset=pr.off0 * g, mass_scale=a.mass_scale, snap=list(range(len(tipf))))
    QX, QZ, QN = [], [], []
    for k in range(len(tipf)):
        Q = r["snap"][k]; m = np.abs(Q[:, 1] - tipf[k, 1]) < 0.0025; QX.append(Q[m, 0]); QZ.append(Q[m, 2]); QN.append(int(m.sum()))
    DX, DZ, DN = [], [], []
    for j in range(K):
        D = pr.pts[i0 + j]; m = np.abs(D[:, 1] - tip[j, 1]) < 0.004; DX.append(D[m, 0]); DZ.append(D[m, 2]); DN.append(int(m.sum()))
    q = lambda v: np.round(np.concatenate(v) * 1e4).astype(np.int16)
    np.savez_compressed(f"{a.out}_p{p}.npz", Ffine=r["force"].astype(np.float32), Fm=Fm.astype(np.float32), tip=tip.astype(np.float32), tipf=tipf.astype(np.float32),
                        qx=q(QX), qz=q(QZ), qn=np.array(QN), dx=q(DX), dz=q(DZ), dn=np.array(DN), up=u, x=np.array([g, nu, mu, tau]), E0=a.E0, Eb=a.Eb)
    Fd = r["force"][:, 2].reshape(-1)[: (K - 1) * u + 1]; Fdata = [Fd[0]] + [Fd[1 + 3 * (j - 1) : 1 + 3 * j].mean() for j in range(1, K)]
    print(f"poke {p}: {K} data frames, {len(tipf)} fine frames, slab particles {min(QN)}-{max(QN)}, {time.time() - t0:.0f} s", flush=True)
    print("  sim Fz (data frames, scaled to Eb):", np.round(np.array(Fdata) * a.Eb / a.E0, 1).tolist(), flush=True)
    print("  meas Fz:", np.round(Fm[:, 2], 1).tolist(), flush=True)
