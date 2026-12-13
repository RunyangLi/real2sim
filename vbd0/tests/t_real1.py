import numpy as np, vr, v_vbd, time, sys, warp as wp
M = np.load('/home/claude/agent0/mesh_small.npz'); V = M['V'].astype(float); T = M['T']; tri = M['tri']
tips = np.tile(np.array([0.0, 0.0, 0.3]), (3, 1)); axes = np.tile(np.array([0.0, 0.0, 1.0]), (3, 1))
pb = vr.Problem(V, T, tri, 0.140, np.eye(3), np.zeros(3), tips, axes, sub=4)
th = dict(sig_eq=6379.79 * 0.6, ep=0.04, H=0.6, s=4.0, g1=0.4, sx=1.0, sz=1.0, rod=0.0, zf=0.0)
W = v_vbd.WSim(pb); X0 = W.set_theta(th); x1 = X0; x2 = X0; B = np.zeros((W.ne, 3, 3)); Wm = np.zeros(W.ne); G, mat = W.bld[0], W.bld[1]
orig_ls = W.lin_solve; orig_fac = W.factor; orig_en = W.energy; log = []
def ls(c, rhs, **k):
    t = time.time(); y, mv, ok = orig_ls(c, rhs, **k); log.append(f"gmres mv {mv} ok {ok} {time.time()-t:.1f}s slope {(-rhs*y).sum():.2e}"); return y, mv, ok
def fac(c):
    t = time.time(); orig_fac(c); log.append(f"FACTOR {time.time()-t:.1f}s")
W.lin_solve = ls; W.factor = fac
for k in range(1, int(sys.argv[1]) + 1):
    log.clear(); t = time.time(); x, Fs, c = W.solve_step(k, x1, x2, B, Wm, tol=1e-6, max_sweeps=0)
    print(k, f"{time.time()-t:.0f}s", {a: b[-1] for a, b in W.stats.items() if a != "sweeps"}, "|", "; ".join(log), flush=True)
    E = vr.elem(x, G, mat, B, Wm, pb.h); B, Wm, _ = vr.hist_update(E); x2 = x1; x1 = x
