import sys, time, numpy as np
sys.path[:0] = ["/home/claude/stage4", "/home/claude/stage3", "/home/claude/stage2"]
import warp as wp
wp.config.quiet = True
import unified_sim as US, s3_var as S3, s4_var as S4
M = np.load("/home/claude/stage2/u9_local.npz"); V, T, tri = M["V"], M["T"], M["tri"]
sim = US.UniSim(V, T, 0.140, device="cpu", tri=tri); X0 = V.copy(); X0[:, 2] -= X0[:, 2].min(); top = X0[:, 2].max(); nf = 8; fps = 2000.0
tips = np.array([[0.004, -0.006, top + 0.001 - 0.0006 * k] for k in range(nf)]); axes = np.tile([0.0, 0.0, 1.0], (nf, 1))
kw = dict(mat=2, hmu=42617.8, ha=12.5, gterms=[[0.4, 0.05]], fps=fps, settle=0.0005, win=(1, nf - 1), dt_target=9e-6)
a = S3.run_poke_v3(sim, X0, tips, axes, **kw); b = S4.run_poke_v4(sim, X0, tips, axes, **kw)
print("law0 vs v3: max|dF|", np.abs(a["F"] - b["F"]).max(), "max|dX|", np.abs(a["Xw"] - b["Xw"]).max(), "Fz", a["F"][0, -1, 2])
c = S4.run_poke_v4(sim, X0, tips, axes, mat=2, hmu=6000.0, ha=0.08, eta=1.0, dd=1.0, law=1, hh=0.6, hs=4.0, gterms=[[0.4, 0.05]], fps=fps, settle=0.0005, win=(1, nf - 1), dt_target=9e-6)
print("law1 H0.6: Fz", c["F"][0, -1, 2], "kap min", c["kap"].min(), "wmax max", c["wmax"].max(), "dt", c["dt"], "sub", c["sub"], "madd", c["madd_frac"][0, -1], "et", c["et_inst"])
