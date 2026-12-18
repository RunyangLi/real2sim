import sys, numpy as np
from common import ROOT, lame
z = np.load(f"{ROOT}/logs/s2/{sys.argv[1]}.npz", allow_pickle=True); w = int(sys.argv[2])
X, F, P, res = z["X"], z["F"], z["P"], z["res"]; V = z["V"]; combos = z["combos"]; M = z["mass"][w]
print("E,nu", combos[w], "mass", M, "frames", X.shape[1], "Fsamples", F.shape[0])
A = np.ptp(V[:, 2]); top = V[:, 2] > V[:, 2].max() - 1e-6; bot = V[:, 2] < V[:, 2].min() + 1e-6
for f in range(0, X.shape[1] - 1, max(1, (X.shape[1] - 1) // 12)):
    k = 4 * f + 3 if F.shape[0] > 4 * f + 3 else F.shape[0] - 1
    x = X[w, f + 1]; zt = x[top, 2].mean(); zb = x[bot, 2].mean(); zmin = x[:, 2].min(); zmax = x[:, 2].max()
    print(f"f{f:3d} top {zt:.4f} bot {zb:.4f} zmin {zmin:.4f} zmax {zmax:.4f} Ftool {np.round(F[k, w, 1], 3)} Ftab {np.round(F[k, w, 0], 3)} dPdt {np.round((P[k+1, w]-P[k, w])*120, 3)} res {np.round(res[k, w], 3)}")
