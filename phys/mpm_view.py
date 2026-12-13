"""Cross-section pictures of one MPM poke: particles in a thin vertical slab through the stick axis, at a few frames."""
import argparse, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cmaes_dice as C

ap = argparse.ArgumentParser()
ap.add_argument("take"); ap.add_argument("--model_glb", default=None); ap.add_argument("--frames", required=True)
ap.add_argument("--x", default="1.236,0.1,0.5,0.0"); ap.add_argument("--poke", type=int, default=2)
ap.add_argument("--voxel", type=float, default=0.005); ap.add_argument("--ppc", type=int, default=2)
ap.add_argument("--substeps", type=int, default=30); ap.add_argument("--iters", type=int, default=100); ap.add_argument("--mass_scale", type=float, default=30.0)
ap.add_argument("--E0", type=float, default=37000.0); ap.add_argument("--mass", type=float, default=0.140); ap.add_argument("--device", default=None)
ap.add_argument("--config", default="{}"); ap.add_argument("--snap", default="6,11,16,21"); ap.add_argument("--out", default="out/view")
ap.add_argument("--fit", default="1,2"); ap.add_argument("--val", default="3,4")
a = ap.parse_args()
pr = C.Problem(a); g, nu, mu, tau = [float(v) for v in a.x.split(",")]; snap = [int(v) for v in a.snap.split(",")]
i0, i1 = pr.runs[a.poke - 1]; tip = pr.tk["tip"][i0 : i1 + 1]; Fm = pr.tk["F"][i0 : i1 + 1] - pr.tk["F"][max(i0 - 3, 0) : i0 + 2].mean(0)
r = pr.M.simulate_poke_mpm((pr.P0 - pr.c0) * g + pr.c0, pr.sp0 * g, pr.surf, pr.bottom, a.E0, nu, tip, 0.010, mass=a.mass, voxel=a.voxel, friction=mu,
                           damping=tau, substeps=a.substeps, iters=a.iters, tol=1e-6, device=pr.dev, solver="gs", surf_offset=pr.off0 * g,
                           mass_scale=a.mass_scale, snap=snap, config=json.loads(a.config))
print("config", a.config, "| sim Fz:", np.round(r["force"][:, 2], 1).tolist())
print("measured Fz:", np.round(Fm[:, 2], 1).tolist())
sv = dict(Fs=r["force"], Fm=Fm, tip=tip, snap=np.array(snap), x=np.array([g, nu, mu, tau]))
fig, axs = plt.subplots(1, len(snap), figsize=(4.6 * len(snap), 5.2), dpi=100)
for ax, k in zip(np.atleast_1d(axs), snap):
    Q = r["snap"][k]; m = np.abs(Q[:, 1] - tip[k, 1]) < 0.0025
    ax.plot(1e3 * Q[m, 0], 1e3 * Q[m, 2], ".", ms=1.5, color="tab:blue")
    D = pr.pts[i0 + k]; md = np.abs(D[:, 1] - tip[k, 1]) < 0.004
    ax.plot(1e3 * D[md, 0], 1e3 * D[md, 2], ".", ms=4, color="tab:red")
    sv[f"Q{k}"] = Q[m][:, [0, 2]].astype(np.float32); sv[f"D{k}"] = D[md][:, [0, 2]].astype(np.float32)
    x0 = 1e3 * tip[k, 0]; z0 = 1e3 * tip[k, 2]
    ax.plot([x0 - 10, x0 - 10, x0 + 10, x0 + 10], [z0 + 120, z0, z0, z0 + 120], "k-", lw=1)
    ax.set_title(f"frame {k}: tip z {z0:.0f} mm, Fz sim {r['force'][k, 2]:.1f} / meas {Fm[k, 2]:.1f} N", fontsize=9)
    ax.set_aspect("equal"); ax.set_xlim(x0 - 130, x0 + 130); ax.set_ylim(-5, 200)
fig.tight_layout(); fig.savefig(a.out + ".png"); np.savez_compressed(a.out + ".npz", **sv); print("saved", a.out + ".png", a.out + ".npz")
