import numpy as np, sys
sys.path[:0] = ["/home/lirunyang/r2s_pokeflex/phys", "/home/lirunyang/r2s_pokeflex/stage1", "/home/lirunyang/r2s_pokeflex/stage2"]
import unified_sim as US, s2_var as S2V
O = "/home/lirunyang/r2s_pokeflex/stage2/out/"
for tag, kA in (("cal_u9_prod", None), ("cal_u9_area_4", 96923655.1994907)):
    Z = np.load(O + tag + ".npz"); V, T, tri = Z["V"], Z["T"], Z["tri"]; sim = US.UniSim(V, T, 0.140, device="cpu", tri=tri); m = sim.masses(); A = S2V.node_area_all(sim)
    w0, w1 = map(int, Z["win"]); F = Z["F"][w0:w1 + 1, 2]; kp = int(np.argmax(F)); X = Z["Xw"][kp].astype(float); tp = Z["tips"][w0 + kp]; ax = Z["axes"][w0 + kp]
    q = X - tp; h = q @ ax; rv = q - np.outer(h, ax); d = np.linalg.norm(rv, axis=1); ins = (h > 0) & (h < 0.19) & (d < 0.01); pr = 0.01 - d
    end = ins & ~((pr < h) & (d > 1e-9)); side = ins & (pr < h) & (d > 1e-9); pe = np.where(end, h, pr)
    k = m * 4e8 if kA is None else kA * A
    fe = (k * pe)[end]; fs = (k * pe)[side]
    print(tag, "peak %.2f N frame %d | end n %d sum %.2f N maxpen %.2f mm | side n %d sum %.2f N maxpen %.2f" % (F[kp], kp, end.sum(), fe.sum(), 1e3 * pe[end].max(), side.sum(), fs.sum(), 1e3 * pe[side].max() if side.any() else 0))
    e = np.where(end)[0]; o = e[np.argsort(-pe[e])][:6]
    print("   top end nodes pen mm", np.round(1e3 * pe[o], 2).tolist(), "m/A", np.round(m[o] / A[o], 3).tolist(), "r mm", np.round(1e3 * d[o], 1).tolist())
    print("   force-weighted m/A (end) %.3f, area-weighted %.3f, mean pen end %.2f mm (force-wtd %.2f)" % ((m[e] / A[e] * fe).sum() / fe.sum(), m[e].sum() / A[e].sum(), 1e3 * pe[e].mean(), 1e3 * (pe[e] * fe).sum() / fe.sum()))
    print("   kA equiv (prod geometry: wc2 * sum m pen / sum A pen) %.4g" % (4e8 * (m[e] * pe[e]).sum() / (A[e] * pe[e]).sum()))
    print("   F at frames", np.round(F[::6], 1).tolist())
