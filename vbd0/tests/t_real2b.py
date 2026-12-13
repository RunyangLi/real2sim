"""Local reproduction of T1 first frames on the real mesh (CPU Warp); saves the state before each step for diagnosis."""
import numpy as np, vr, v_vbd, time, sys, pickle
M = np.load('/home/claude/agent0/mesh_small.npz'); V = M['V'].astype(float); T = M['T']; tri = M['tri']; z = np.load('res/pull/setup12.npz'); nf = int(sys.argv[1])
pb = vr.Problem(V, T, tri, 0.140, z['R1'], z['t1'], z['tips1'][:nf].astype(float), z['axes1'][:nf].astype(float), sub=4)
th = dict(sig_eq=6379.790443573088 * 0.6, ep=0.04, H=0.6, s=4.0, g1=0.4, sx=1.0, sz=1.0, rod=0.0, zf=float(z['zf1']))
W = v_vbd.WSim(pb); X0 = W.set_theta(th); st = pickle.load(open('/tmp/st_41.pkl', 'rb')); x1, x2, B, Wm = st['x1'], st['x2'], st['B'], st['Wm']; G, mat = W.bld[0], W.bld[1]; t0 = time.time()
for k in range(41, pb.N + 1):
    x, Fs, c = W.solve_step(k, x1, x2, B, Wm, tol=1e-6, max_sweeps=0)
    print(k, f"{time.time()-t0:.0f}s", {a: b[-1] for a, b in W.stats.items() if a != "sweeps"}, "Fs", np.round(Fs, 3), flush=True)
    E = vr.elem(x, G, mat, B, Wm, pb.h, np.ones(W.ne)); B, Wm, _ = vr.hist_update(E); x2 = x1; x1 = x
