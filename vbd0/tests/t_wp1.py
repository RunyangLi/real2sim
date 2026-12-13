"""v_vbd.py (Warp) against vr.py (numpy) on the cube poke."""
import numpy as np, vr, v_vbd, time, sys
exec(open('t_vr2.py').read().split("t0_ = time.time(); rt")[0])
th = dict(tt, sig_eq=tt["sig_eq"] * 1.15, ep=0.05, H=0.5, s=3.0, sx=1.02, sz=0.97, rod=0.0004, zf=0.0003)
r = vr.forward(pb, th); W = v_vbd.WSim(pb); W.set_theta(th); bld = pb.build(th); X = lambda j: r["xs"][j + 1]; rng = np.random.default_rng(0)
for k in (2, pb.ns + 5, pb.ns + 9, pb.ns + 14, pb.N):
    x = X(k) + 2e-5 * rng.normal(size=X(k).shape); o = vr.step_eval(pb, th, bld, k, x, X(k - 1), X(k - 2), r["Bs"][k - 1], r["Wms"][k - 1], want_K=True)
    c = W.con(k); W.load(x, X(k - 1), X(k - 2), r["Bs"][k - 1], r["Wms"][k - 1]); rn, ref = W.residual(c); Rw = W.R.numpy(); v = rng.normal(size=x.shape)
    Kv = W.Kv(c, v); KTv = W.Kv(c, v, 1); K = o["K"]
    print(f"step {k}: R err {np.abs(Rw - o['R']).max():.1e} of {np.abs(o['R']).max():.1e} | Fs err {np.abs(-W.fs.numpy().sum(0) - o['Fs']).max():.1e} | Kv err {np.abs(Kv.ravel() - K @ v.ravel()).max() / np.abs(Kv).max():.1e} KTv err {np.abs(KTv.ravel() - K.T @ v.ravel()).max() / np.abs(Kv).max():.1e} Jmin {o['E']['J'].min():.2f}")
    # PSD blocks: compare with numpy PSD tangent diagonal blocks
    Hi = W.blocks(c); Kp = vr.step_eval(pb, th, bld, k, x, X(k - 1), X(k - 2), r["Bs"][k - 1], r["Wms"][k - 1], want_K=True, psd=True)["K"].toarray(); n = len(x)
    Hd = np.array([Kp[3 * i:3 * i + 3, 3 * i:3 * i + 3] for i in range(n)]); Hw = np.linalg.inv(Hi)
    print("   block diff (expected: B term and side-contact curvature only)", np.abs(Hw - Hd).max() / np.abs(Hd).max())
t0 = time.time(); rw = W.forward(th, tol=1e-9, max_sweeps=5); print("warp forward", round(time.time() - t0, 1), "s; newton per step", rw["stats"]["newton"].tolist(), "mv", int(rw["stats"]["mv"].sum()), "fac", int(rw["stats"]["fac"].sum()), "res max", rw["stats"]["res"].max())
print("trajectory diff max", max(np.abs(a - b).max() for a, b in zip(rw["xs"], r["xs"])), "Fs diff", np.abs(rw["Fs"] - r["Fs"]).max(), "of", np.abs(r["Fs"]).max())
