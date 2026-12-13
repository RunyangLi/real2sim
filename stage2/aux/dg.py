import numpy as np, sys
sys.path.insert(0, "/home/lirunyang/r2s_pokeflex/phys")
import drop_data as DD
from drop_eval import DropProblem
PH = "/home/lirunyang/r2s_pokeflex/phys"
dp = DropProblem(f"{PH}/takes/FoamDice_drops.npz", f"{PH}/takes/dice_mesh_u9.npz", f"{PH}/takes/drop_poses.npz", f"{PH}/takes/drop_flight.npz")
for i in range(3):
    d = dp.drops[i]; P = d["pts"]; Pz = dp.poses[i]; R, t = Pz["R"], Pz["t"]; low = DD.low_point(R, t, dp.H, dp.RAD) - dp.start[i]["zf"]
    sp = np.linalg.norm(np.diff(t, axis=0), axis=1) * 60
    print("D%d" % (i + 1), "pts", P.shape, P.dtype, "nv", d["nv"][:3], "frames", len(t), "low min %.4f" % low.min(), "argmin", int(np.argmin(low)), "zf", dp.start[i]["zf"])
    o = np.argsort(low)[:8]; print("  lowest frames", o.tolist(), np.round(1e3 * low[o], 1).tolist(), "speed", np.round(sp[np.minimum(o, len(sp) - 1)], 2).tolist())
    print("  last frames low", np.round(1e3 * low[-6:], 1).tolist(), "speed", np.round(sp[-5:], 2).tolist())
    for j in o[:3]:
        f_ = P[j][:d["nv"][j]] if P.ndim == 3 else P[j]; z = np.sort(f_[:, 2])[:5]; print("  frame", j, "zmin pts", np.round(1e3 * z, 2).tolist(), "zlow", round(1e3 * d["zlow"][j], 2), "n", len(f_))
