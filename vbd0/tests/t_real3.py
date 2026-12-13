import numpy as np, vr, v_vbd, time, sys, pickle, warp as wp
M = np.load('/home/claude/agent0/mesh_small.npz'); V = M['V'].astype(float); T = M['T']; tri = M['tri']; z = np.load('res/pull/setup12.npz'); nf = 10
pb = vr.Problem(V, T, tri, 0.140, z['R1'], z['t1'], z['tips1'][:nf].astype(float), z['axes1'][:nf].astype(float), sub=4)
th = dict(sig_eq=6379.790443573088 * 0.6, ep=0.04, H=0.6, s=4.0, g1=0.4, sx=1.0, sz=1.0, rod=0.0, zf=float(z['zf1']))
W = v_vbd.WSim(pb); W.set_theta(th); st = pickle.load(open(f'/tmp/st_{sys.argv[1]}.pkl', 'rb')); k = st['k']; x1, x2, B, Wm = st['x1'], st['x2'], st['B'], st['Wm']; G, mat, cp, _ = W.bld
c = W.con(k); W.load(2 * x1 - x2, x1, x2, B, Wm); r, ref = W.residual(c); W.factor(c); tp, ax, vs, _ = pb.pose(k, th); tp1, ax1, _, _ = pb.pose(k - 1, th)
def info(i, x):
    q = x[i] - tp; hh = q @ ax; d = np.linalg.norm(q - hh * ax); q1 = x1[i] - tp1; h1 = q1 @ ax1; d1 = np.linalg.norm(q1 - h1 * ax1)
    return f"node {i}: h {hh*1e3:.4f} pr {(cp['rad']-d)*1e3:.4f} mm | prev h {h1*1e3:.4f} pr {(cp['rad']-d1)*1e3:.4f} | pen {(cp['zf']-x[i,2])*1e3:.4f}"
for it in range(int(sys.argv[2])):
    R = W.R.numpy().copy(); xn = W.x.numpy().copy(); e0 = W.energy(c); dx, mv, ok = W.lin_solve(c, -R, nps=1)
    if mv > 25: W.factor(c)
    slope = (R * dx).sum(); a = min(1.0, 5e-3 / np.abs(dx).max()); na = 0
    dn = np.linalg.norm(dx, axis=1); im = np.argsort(-dn)[:3]; eps = cp["eps_v"] * pb.h
    for i in im:
        u = xn[i] - x1[i]; uf = np.linalg.norm(u[:2]) / eps; us = u - pb.h * vs; us = us - (us @ ax1) * ax1
        print(f"   big dx node {i}: |dx| {dn[i]*1e3:.3f} mm dx {np.round(dx[i]*1e3,3)} z-zf {1e3*(xn[i,2]-cp['zf']):.3f} | {info(i, xn)} | floor |u|/eps {uf:.2f} stick |u|/eps {np.linalg.norm(us)/eps:.2f} surf {i in set(np.unique(tri))}")
    print("   nodes with |dx| > 0.2 mm:", (dn > 2e-4).sum(), "; floor-contact nodes", (xn[:, 2] < cp["zf"]).sum(), "stick-contact nodes", (np.linalg.norm(W.fs.numpy(), axis=1) > 0).sum())
    while a > 1e-7:
        W.setx(xn + a * dx); e1 = W.energy(c)
        if e1 <= e0 + 1e-4 * a * slope + 1e-14 * abs(e0): break
        a *= 0.5; na += 1
    r2, ref = W.residual(c); rn = np.linalg.norm(W.R.numpy(), axis=1); top = np.argsort(-rn)[:2]
    E = vr.elem(W.x.numpy(), G, mat, B, Wm, pb.h, W.rJ)
    print(f"it {it}: res {r/ref:.2e} -> {r2/ref:.2e} mv {mv} slope {slope:.2e} a {a:.3g} dE {e1-e0:.2e} |dx| {np.abs(dx).max()*1e3:.3f} mm; Jmin {E['J'].min():.3f} nJ<0.1 {(E['J']<0.1).sum()} | top |R| {rn[top[0]]:.2e} {info(top[0], W.x.numpy())}", flush=True)
    r = r2
