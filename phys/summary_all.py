"""Pack the unified replays of all takes and drops into one small npz (printed as base64) for plotting elsewhere.

    python summary_all.py out/unified/all_u9
"""
import sys, json, io, base64, numpy as np
from poke_real import load_take

d = sys.argv[1]; S = json.load(open(d + "/summary.json")); out = {}; rows = []
for n, t in S["takes"].items():
    tk = load_take(f"takes/FoamDice_T{n}.npz"); D = np.load(f"{d}/take_T{n}.npz"); F = D["F"]; f0 = int(D["f0"]); nf = len(tk["F"])
    Fs = np.full(nf, np.nan); Fs[f0 : f0 + len(F)] = F[:, 2]
    out[f"T{n}_Fmeas"] = tk["F"][:, 2]; out[f"T{n}_Fsim"] = Fs; out[f"T{n}_tipz"] = tk["tip"][:, 2]
    for p in t["pokes"]:
        i0, i1 = p["frames"]; Fm = tk["F"][i0 : i1 + 1, 2] - tk["F"][max(i0 - 3, 0) : i0 + 2, 2].mean(); Fz = F[i0 - f0 : i1 - f0 + 1, 2]
        s = float((Fz * Fm).sum() / (Fz * Fz).sum())
        rows.append([int(n), p["poke"], i0, i1, p["peak_meas"], p["peak_sim"], p["peak_err_pct"], p["rFz"], p["rF"], p["rS"], p["rT"], p["drift_data"],
                     p["drift_sim"], p["drift_err"], p["yaw_data"], p["yaw_sim"], p["minJ"], s, p["tip_z_min"], p["top_rest"]])
out["rows"] = np.array(rows, float)
for i in S["drops"]:
    Z = np.load(f"{d}/drop_{i}.npz"); out[f"D{i}_zs"] = Z["com"][:, 2]; out[f"D{i}_zo"] = Z["zo"]; out[f"D{i}_xys"] = Z["com"][:, :2]
out["meta"] = np.array(json.dumps(dict(mesh=S["mesh"], drops=S["drops"], takes={k: {kk: v[kk] for kk in ("f0", "f1", "skipped", "pose_rms_mm", "stick_clear_mm", "sec")} for k, v in S["takes"].items()})))
buf = io.BytesIO(); np.savez_compressed(buf, **out); print(base64.b64encode(buf.getvalue()).decode())
