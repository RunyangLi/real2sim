import numpy as np, vr
exec(open('t_vr2.py').read().split("t0_ = time.time(); rt")[0])
th = dict(tt, sig_eq=tt["sig_eq"] * 1.15, ep=0.05, H=0.5, s=3.0, sx=1.02, sz=0.97, rod=0.0004, zf=0.0003); bld = pb.build(th); r = vr.forward(pb, th)
k = pb.ns + 9; X = lambda j: r["xs"][j + 1]; x = X(k) + 1e-5 * np.random.default_rng(0).normal(size=X(k).shape); R = vr.step_eval(pb, th, bld, k, x, X(k-1), X(k-2), r["Bs"][k-1], r["Wms"][k-1])["R"]; e = 1e-8; err = 0
for i in range(len(x)):
    for c in range(3):
        xp = x.copy(); xp[i, c] += e; xm = x.copy(); xm[i, c] -= e
        d = (vr.step_energy(pb, th, bld, k, xp, X(k-1), X(k-2), r["Bs"][k-1], r["Wms"][k-1]) - vr.step_energy(pb, th, bld, k, xm, X(k-1), X(k-2), r["Bs"][k-1], r["Wms"][k-1])) / (2 * e); err = max(err, abs(d - R[i, c]))
print("energy gradient vs residual: max err", err, "of", np.abs(R).max(), "its", r["its"].max())
