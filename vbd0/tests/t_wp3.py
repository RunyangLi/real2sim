import numpy as np, vr, v_vbd, time, sys
exec(open('t_vr2.py').read().split("t0_ = time.time(); rt")[0])
th = dict(tt, sig_eq=tt["sig_eq"] * 1.15, ep=0.05, H=0.5, s=3.0, sx=1.02, sz=0.97, rod=0.0004, zf=0.0003)
r = vr.forward(pb, th); W = v_vbd.WSim(pb); W.set_theta(th); X = lambda j: r["xs"][j + 1]; bld = pb.build(th); G, mat, cp, _ = bld
k = 12; c = W.con(k); W.load(2 * X(k - 1) - X(k - 2), X(k - 1), X(k - 2), r["Bs"][k - 1], r["Wms"][k - 1])
for _ in range(60):
    W.sweep(c)
xa = W.x.numpy(); W.sweep(c); xb = W.x.numpy(); W.sweep(c); xc = W.x.numpy(); W.residual(c); R = W.R.numpy()
mv = np.linalg.norm(xb - xa, axis=1); top = np.argsort(-mv)[:5]; tp, ax, vs, _ = pb.pose(k, th); tp1, ax1, _, _ = pb.pose(k - 1, th)
for i in top:
    out = []
    for xx in (xa, xb, xc, X(k)):
        q = xx[i] - tp; hh = q @ ax; d = np.linalg.norm(q - hh * ax); out.append(f"h {hh*1e3:.3f} pr {(cp['rad']-d)*1e3:.3f} pen {(cp['zf']-xx[i,2])*1e3:.4f}")
    q1 = X(k-1)[i] - tp1; print(i, f"move {mv[i]*1e3:.4f} mm |R| {np.linalg.norm(R[i]):.2e}", " | ".join(out), "| lag h1", round((q1 @ ax1) * 1e3, 3))
print("---")
Hi = W.blocks(c); Rv = W.R.numpy(); step = np.einsum("nij,nj->ni", Hi, Rv); top = np.argsort(-np.linalg.norm(Rv, axis=1))[:4]; xx = W.x.numpy(); eps = cp["eps_v"] * pb.h
for i in top:
    q = xx[i] - tp; hh = q @ ax; d = np.linalg.norm(q - hh * ax); q1 = X(k-1)[i] - tp1; h1 = q1 @ ax1; u = (xx[i] - X(k-1)[i] - pb.h * vs); u = u - (u @ ax1) * ax1
    print(i, "R", np.round(Rv[i], 4), "newton step mm", np.round(step[i] * 1e3, 5), f"h {hh*1e3:.3f} pr {(cp['rad']-d)*1e3:.3f} lag h1 {h1*1e3:.3f} |u|/eps {np.linalg.norm(u)/eps:.2f} eig Hinv", np.round(np.linalg.eigvalsh(np.linalg.inv(Hi[i])), 0))
for s_ in range(6):
    W.sweep(c); rn, ref = W.residual(c); print("sweep", s_, "res", rn / ref, "x[top0]", W.x.numpy()[top[0]])
