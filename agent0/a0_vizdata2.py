"""agent0 reporting helper 2: deformed surfaces on the held-out take for the remaining runs (same encoding as a0_vizdata.py)."""
import os, json, numpy as np
from a0_common import *
import a0_obs as O
Z0 = np.load(RUN + "/viz_data.npz"); cen = Z0["cen"].astype(float); out = {}
for tag in ["A_L1_agent", "B_L1_fixed", "B_L1_agent", "C_L1_fixed", "C_L1_agent"]:
    r = json.load(open(f"{A0}/out/{tag}/result.json")); sc = r["scenario"]; s = O.load_scene(sc, "L1"); pub = s["pub"]; V = np.load(r["shape"]); mat = dict(pub["mat_init"], **r["mat"]); p = r["poses"]["3"]
    job = make_job(3, V, mat, p["R"], p["t"], s["takes"][3]["traj"], zf=pub["z_floor"] + r["align"]["table"], rod_shift=r["align"]["rod"]); X = np.load(f"{CACHE}/fw_{job_key(job)}.npz")["Xs"][::2].astype(float)
    Q = np.round((X - cen) / 2e-5).astype(np.int32); D = Q.copy(); D[1:] = Q[1:] - Q[:-1]; assert np.abs(D).max() < 32767; out[f"X_{tag}_T3"] = D.astype(np.int16)
np.savez(RUN + "/viz_data2.npz", **out); print({k: v.shape for k, v in out.items()})
