import numpy as np, vr, v_vbd, time, sys, warp as wp
exec(open('t_vr2.py').read().split("t0_ = time.time(); rt")[0])
th = dict(tt, sig_eq=tt["sig_eq"] * 1.15, ep=0.05, H=0.5, s=3.0, sx=1.02, sz=0.97, rod=0.0004, zf=0.0003)
r = vr.forward(pb, th); W = v_vbd.WSim(pb); W.set_theta(th); X = lambda j: r["xs"][j + 1]; bld = pb.build(th)
# energy consistency: GPU energy vs numpy step_energy, and gradient vs residual
k = pb.ns + 9; c = W.con(k); x = X(k) + 1e-5 * np.random.default_rng(0).normal(size=X(k).shape); W.load(x, X(k-1), X(k-2), r["Bs"][k-1], r["Wms"][k-1])
print("energy gpu", W.energy(c), "numpy", vr.step_energy(pb, th, bld, k, x, X(k-1), X(k-2), r["Bs"][k-1], r["Wms"][k-1]))
for k in range(1, 9):
    W.stats = dict(sweeps=[], newton=[], res=[], mv=[], fac=[]); x, Fs, c = W.solve_step(k, X(k-1), X(k-2), r["Bs"][k-1], r["Wms"][k-1], tol=1e-9)
    print(k, {a: b[-1] for a, b in W.stats.items()}, "dx to ref", np.abs(x - X(k)).max())
