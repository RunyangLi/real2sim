import sys, numpy as np
d = np.load(sys.argv[1]); Xs = d["Xs"].astype(float); F = d["F"]; f0 = int(d["f0"]); a, b = int(sys.argv[2]), int(sys.argv[3])
from poke_real import load_take
tk = load_take("takes/FoamDice_T1.npz"); c = Xs.mean(1)
for i in range(a, b + 1):
    k = i - f0; v = np.linalg.norm(c[k] - c[k - 1]) * 30 if k else 0.0; sp = np.linalg.norm(Xs[k] - Xs[k - 1], axis=1).max() * 30 if k else 0.0
    print("%3d Fsim %6.1f %6.1f %6.1f Fz_meas %6.1f tip %6.1f %6.1f %6.1f | centre %6.1f %6.1f %6.1f v %.2f max node speed %.2f m/s zmin %.1f zmax %.1f" % (
        i, *F[k], tk["F"][i, 2], *(1e3 * tk["tip"][i]), *(1e3 * c[k]), v, sp, 1e3 * Xs[k][:, 2].min(), 1e3 * Xs[k][:, 2].max()))
