import numpy as np, vr, v_vbd, time, sys, warp as wp
exec(open('t_vr2.py').read().split("t0_ = time.time(); rt")[0])
th = dict(tt, sig_eq=tt["sig_eq"] * 1.15, ep=0.05, H=0.5, s=3.0, sx=1.02, sz=0.97, rod=0.0004, zf=0.0003)
r = vr.forward(pb, th); W = v_vbd.WSim(pb); W.set_theta(th); X = lambda j: r["xs"][j + 1]; bld = pb.build(th)
k = 7; c = W.con(k); x0 = 2 * X(k-1) - X(k-2); W.load(x0, X(k-1), X(k-2), r["Bs"][k-1], r["Wms"][k-1])
print("guess: |x0-ref|", np.abs(x0 - X(k)).max(), "energy", W.energy(c), "res", W.residual(c), "energy at ref", vr.step_energy(pb, th, bld, k, X(k), X(k-1), X(k-2), r["Bs"][k-1], r["Wms"][k-1]))
for i in range(8):
    W.sweep(c); print(" sweep", i, "energy", W.energy(c), "res", W.residual(c)[0], "|x-ref|", np.abs(W.x.numpy() - X(k)).max())
W.factor(c); R = W.R.numpy().copy(); xn = W.x.numpy().copy(); e0 = W.energy(c)
for name, dx in (("gmres", W.lin_solve(c, -R)[0]), ("lu", -W.lu.solve(R.ravel()).reshape(-1, 3))):
    sl = (R * dx).sum(); out = [name, "slope", sl, "|dx|max", np.abs(dx).max()]
    for a in (1, 0.3, 0.1, 0.03, 0.01, 1e-3, 1e-4):
        W.setx(xn + a * dx); out.append((a, W.energy(c) - e0))
    print(*out)
