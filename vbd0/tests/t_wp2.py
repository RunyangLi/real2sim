import numpy as np, vr, v_vbd, time, sys
exec(open('t_vr2.py').read().split("t0_ = time.time(); rt")[0])
th = dict(tt, sig_eq=tt["sig_eq"] * 1.15, ep=0.05, H=0.5, s=3.0, sx=1.02, sz=0.97, rod=0.0004, zf=0.0003)
r = vr.forward(pb, th); W = v_vbd.WSim(pb); W.set_theta(th); X = lambda j: r["xs"][j + 1]
for k in range(1, pb.N + 1):
    c = W.con(k); W.load(2 * X(k - 1) - X(k - 2) if k > 1 else X(k - 1), X(k - 1), X(k - 2), r["Bs"][k - 1], r["Wms"][k - 1]); hist = []
    for it in range(60):
        rn, ref = W.residual(c); hist.append(rn / ref)
        for _ in range(5):
            W.sweep(c)
    print(k, "res every 5 sweeps:", " ".join(f"{v:.0e}" for v in hist[:14]), "| final", f"{hist[-1]:.1e}", "dx to ref", f"{np.abs(W.x.numpy() - X(k)).max():.1e}")
