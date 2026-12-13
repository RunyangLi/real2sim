"""agent0 reporting helper (after scoring): collects curves and surfaces of the final models for figures. Reads scenarios/secret (truth) - reporting only."""
import os, json, numpy as np
from a0_common import *
import a0_obs as O
RUNS = ["A_L1_control", "A_L1_fixed", "A_L1_agent", "B_L1_fixed", "B_L1_agent", "C_L1_fixed", "C_L1_agent"]; out = {}; miss = []
t = json.load(open(SCEN + "/secret/truth.json")); Zt = np.load(t["mesh_truth"]); tri = Zt["tri"]; sv = np.unique(tri); out["tri"] = tri.astype(np.int32); out["sv"] = sv.astype(np.int32)
out["V_truth"] = Zt["V"][sv].astype(np.float32); out["V_dist"] = np.load(SCEN + "/A/mesh_init.npy")[sv].astype(np.float32)


def q(X, c):
    """(frames, nodes, 3) m -> int16 time-differenced, 0.02 mm"""
    Q = np.round((X - c) / 2e-5).astype(np.int32); D = Q.copy(); D[1:] = Q[1:] - Q[:-1]; assert np.abs(D).max() < 32767; return D.astype(np.int16)


for k, n in enumerate((1, 2, 3)):
    Z = np.load(f"{CACHE}/fw_{t['truth_runs'][k]}.npz"); out[f"Ft_T{n}"] = Z["F"][:, 2].astype(np.float32)
    if n == 3:
        cen = Z["Xs"][0].mean(0).astype(float); out["cen"] = cen; out["Xt_T3"] = q(Z["Xs"][::2].astype(float), cen)
scn = {}
for sc in "ABC":
    s = O.load_scene(sc, "L1"); scn[sc] = s
    for n in (1, 2, 3):
        tk = s["takes"][n]; out[f"Fo_{sc}_T{n}"] = tk["F"][:, 2].astype(np.float32); out[f"tip_{sc}_T{n}"] = tk["tips"].astype(np.float32); out[f"ax_{sc}_T{n}"] = tk["axes"].astype(np.float32)
rng = np.random.default_rng(0); P = scn["A"]["takes"][3]["pts"][::2]; out["Po_T3"] = np.round((np.stack([p[rng.choice(len(p), 400, replace=False)] for p in P]) - cen) / 2e-5).astype(np.int16)
for tag in RUNS:
    r = json.load(open(f"{A0}/out/{tag}/result.json")); sc = r["scenario"]; pub = scn[sc]["pub"]; V = np.load(r["shape"]); out[f"V_{tag}"] = V[sv].astype(np.float32); mat = dict(pub["mat_init"], **r["mat"])
    for n in (1, 2, 3):
        p = r["poses"][str(n)]; job = make_job(n, V, mat, p["R"], p["t"], scn[sc]["takes"][n]["traj"], zf=pub["z_floor"] + r["align"]["table"], rod_shift=r["align"]["rod"]); fn = f"{CACHE}/fw_{job_key(job)}.npz"
        if not os.path.exists(fn):
            miss.append((tag, n)); continue
        Z = np.load(fn); out[f"F_{tag}_T{n}"] = Z["F"][:, 2].astype(np.float32)
        if n == 3 and tag in ("A_L1_control", "A_L1_fixed"):
            out[f"X_{tag}_T3"] = q(Z["Xs"][::2].astype(float), cen)
np.savez(RUN + "/viz_data.npz", **out); print("missing", miss); print({k: v.shape for k, v in out.items() if k.startswith(("X", "Po", "F_"))})
