"""Adjoint of vr.py vs central differences of the full forward on a tiny poke (cube, stick down / sideways / up)."""
import numpy as np, vr, time, sys
nx = int(sys.argv[1]) if len(sys.argv) > 1 else 2
V, T, tri = vr.cube_mesh(nx, 0.04); a = 0.05; R0 = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]]); t0 = np.array([0.0, 0.0, 0.02])
nf = 13; ZL = float(sys.argv[2]) if len(sys.argv) > 2 else 0.030; z = np.concatenate([np.linspace(0.042, ZL, 6), [ZL], np.linspace(ZL + 0.002, 0.043, 6)]); xx = np.concatenate([np.zeros(4), np.linspace(0, 0.004, 5), np.full(4, 0.004)])
tips = np.stack([0.003 + xx, np.full(nf, -0.002), z], 1); axes = np.tile(np.array([0.08, 0.03, 1.0]) / np.linalg.norm([0.08, 0.03, 1.0]), (nf, 1))
pb = vr.Problem(V, T, tri, 0.01, R0, t0, tips, axes, sub=2, settle=0.05, cp=dict(rad=0.012), base=dict(jc=float(sys.argv[3])) if len(sys.argv) > 3 else None)
tt = dict(sig_eq=6379.79 * 0.6, ep=0.04, H=0.6, s=4.0, g1=0.4, sx=1.0, sz=1.0, rod=0.0, zf=0.0, toff=0.0)
t0_ = time.time(); rt = vr.forward(pb, tt); Ft = vr.frame_forces(pb, rt["Fs"]); print("truth forward", round(time.time() - t0_, 1), "s steps", pb.N, "newton its max", rt["its"].max())
print("Fz", np.round(Ft[:, 2], 3)); E = [vr.elem(rt["xs"][k + 1], pb.build(tt)[0], pb.build(tt)[1], rt["Bs"][k], rt["Wms"][k], pb.h, np.ones(len(T))) for k in (pb.ns + 12, pb.N)]
print("Jmin", min(e["J"].min() for e in E), "unloading frac at end", 1 - E[1]["load"].mean(), "Wm max", rt["Wms"][-1].max())
G = pb.build(tt)[0]; surf = np.unique(tri); obs = dict(F=Ft, wF=1.0, wS=1e6, surf={})
for f in (6, 12):
    xf = rt["xs"][1 + pb.ns + f * pb.sub]; d = np.linalg.norm(xf[surf] - tips[f], axis=1); idx = surf[d < 0.03]; nrm = np.zeros((len(idx), 3)); nrm[:, 2] = 1.0
    obs["surf"][f] = (idx, xf[idx].copy(), nrm)
th = dict(tt, sig_eq=tt["sig_eq"] * 1.15, ep=0.05, H=0.5, s=3.0, sx=1.02, sz=0.97, rod=0.0004, zf=0.0003)
L, r, F = vr.run_loss(pb, th, obs); print("loss at init", L, "force part", ((F - Ft)[1:] ** 2).sum())
steps = dict(sig_eq=1e-3, ep=1e-8, H=1e-7, s=1e-6, sx=1e-8, sz=1e-8, rod=1e-9, zf=1e-9, toff=0.0)
t0_ = time.time(); g, L2, lam = vr.adjoint(pb, th, obs, r, steps); print("adjoint", round(time.time() - t0_, 1), "s")
fd = dict(sig_eq=1e-1, ep=2e-6, H=2e-5, s=2e-4, sx=2e-6, sz=2e-6, rod=2e-7, zf=2e-7, toff=1e-4)
for key, st in fd.items():
    tp = dict(th); tm = dict(th); tp[key] += st; tm[key] -= st; d1 = (vr.run_loss(pb, tp, obs)[0] - vr.run_loss(pb, tm, obs)[0]) / (2 * st)
    tp[key] += st; tm[key] -= st; d2 = (vr.run_loss(pb, tp, obs)[0] - vr.run_loss(pb, tm, obs)[0]) / (4 * st)
    print(f"{key:7s} adjoint {g[key]: .8e}  fd {d1: .8e}  fd(2h) {d2: .8e}  rel {abs(g[key] - d1) / (abs(d1) + 1e-30):.2e}")
