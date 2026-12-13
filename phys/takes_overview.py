import numpy as np
from poke_real import load_take
from poke_obj import split_by_force
for n in range(1, 9):
    tk = load_take(f"takes/FoamDice_T{n}.npz"); runs = split_by_force(tk["F"][:, 2]); top = tk["top"][0]; s = []
    for i0, i1 in runs:
        Fm = tk["F"][i0 : i1 + 1, 2] - tk["F"][max(i0 - 3, 0) : i0 + 2, 2].mean(); z = tk["tip"][i0 : i1 + 1]; kd = int(np.argmin(z[:, 2]))
        s.append("%d-%d pk %.0fN dep %.0fmm at (%.0f,%.0f)" % (i0, i1, Fm.max(), 1e3 * (top - z[kd, 2]), 1e3 * z[kd, 0], 1e3 * z[kd, 1]))
    h = tk["hull"]; print(f"T{n}: {len(tk['F'])} fr, top {1e3*top:.0f} mm, box {(1e3*(h.max(0)-h.min(0))).round(0)} centre {(1e3*0.5*(h.max(0)+h.min(0))).round(0)}, axis {tk['axis'].mean(0).round(2)} | " + " ; ".join(s))
