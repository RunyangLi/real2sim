"""Solver diagnostics on T1 (first steps): sweep timing, residual trace, Krylov iteration counts."""
import os, sys, json, time, numpy as np
HOME = os.path.expanduser("~/r2s_pokeflex"); A0 = HOME + "/vbd0"; AG = HOME + "/agent0"; sys.path.insert(0, A0)
import vr, v_vbd, warp as wp
open(A0 + "/run/pids.txt", "a").write(f"{os.getpid()}\t{time.strftime('%Y-%m-%d %H:%M:%S')}\tv_diag {' '.join(sys.argv[1:])}\n")
sub = int(sys.argv[1]); nst = int(sys.argv[2]); nsw = int(sys.argv[3])
t = json.load(open(AG + "/scenarios/secret/truth.json")); M = np.load(t["mesh_truth"]); s = t["setup"]["1"]; m1 = t["mat_truth"]; tr = np.load(f"{AG}/scenarios/secret/traj_T1.npz")
pb = vr.Problem(M["V"].astype(float), M["T"], M["tri"], 0.140, np.array(s["R"], float), np.array(s["t"], float), tr["tips"].astype(float)[:20], tr["axes"].astype(float)[:20], sub=sub)
th = dict(sig_eq=m1["hmu"] * (1.0 - m1["g1"]), ep=m1["ha"], H=m1["hh"], s=m1["hs"], g1=m1["g1"], sx=1.0, sz=1.0, rod=0.0, zf=float(s["zf"]))
W = v_vbd.WSim(pb); X0 = W.set_theta(th); x1 = X0; x2 = X0; B = np.zeros((W.ne, 3, 3)); Wm = np.zeros(W.ne); G, mat = W.bld[0], W.bld[1]
for k in range(1, nst + 1):
    c = W.con(k); W.load(2 * x1 - x2 if k > 1 else x1, x1, x2, B, Wm); r, ref = W.residual(c); tr_ = [r / ref]; t0 = time.time()
    for i in range(nsw // 10):
        for _ in range(10):
            W.sweep(c)
        r, ref = W.residual(c); tr_.append(r / ref)
    wp.synchronize(); ts = time.time() - t0; t0 = time.time(); dx, info, nmv = W.krylov(c, -W.R.numpy(), tol=1e-3); tk = time.time() - t0; xn = W.x.numpy()
    W.x.assign(wp.array(xn + dx, dtype=wp.vec3d, device=W.d)); r2, ref = W.residual(c); t0 = time.time(); dx2, info2, nmv2 = W.krylov(c, -W.R.numpy(), tol=1e-3); tk2 = time.time() - t0
    W.x.assign(wp.array(W.x.numpy() + dx2, dtype=wp.vec3d, device=W.d)); r3, ref = W.residual(c)
    print(f"step {k}: {nsw} sweeps {ts:.2f}s; res/10sw " + " ".join(f"{v:.1e}" for v in tr_[::max(1, len(tr_) // 12)]) + f" | newton1 {nmv} mv {tk:.1f}s info {info} -> {r2 / ref:.1e} | newton2 {nmv2} mv {tk2:.1f}s -> {r3 / ref:.1e}", flush=True)
    x = W.x.numpy(); E = vr.elem(x, G, mat, B, Wm, pb.h); B, Wm, _ = vr.hist_update(E); x2 = x1; x1 = x
