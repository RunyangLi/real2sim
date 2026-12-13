"""vbd0: data for the held-out T3 video of scenario A (truth, fixed flow, agentic run 1). Reads the cached T3 forwards (seeds 3000, 3001) that t3_check used;
recomputes only if a cache file is missing. -> out/viz_t3_A.npz (surface node trajectories every 2nd frame, int16 deltas of 2e-5 m)."""
import os, json, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "4")
from v_common import *
import fl
import sys; SC = sys.argv[1] if len(sys.argv) > 1 else "A"; TAGS = sys.argv[2:] or ["f_A", "a_A_r1"]; pidlog(os.getpid(), "viz_t3 " + SC); TS = json.load(open(A0 + "/scenarios/secret/truth.json")); tri = np.load(A0 + "/scenarios/tri.npy"); sv = np.unique(tri)
pts = {"truth": dict(V=np.load(TS["mesh_truth"])["V"], p=TS["p_truth"])}
for tag in TAGS:
    r = json.load(open(f"{A0}/out/{tag}/result.json")); al = r["align"]
    pts[tag] = dict(V=np.load(f"{A0}/out/{tag}/shape_final.npy"), p=r["final"], rod=al["rod"] * 1e-3, dzf=al["table"] * 1e-3, tau=al["time"] * 1e-3)
out = {}; n0 = fl.CNT.n; c0 = fl.CNT.cached
for k, pt in pts.items():
    Z = fl.RF([fl.job(pt, 3, s) for s in (3000, 3001)], "viz_t3", fl.CNT, max_par=2); F = np.mean([z["F"][:, 2] for z in Z], 0); X = np.mean([z["Xs"].astype(float) for z in Z], 0)
    X = X[-len(F):]; out[f"F_{k}"] = fl.shift(F, pt.get("tau", 0.0)).astype(np.float32); out[f"X_{k}"] = X
cen = out["X_truth"][0].mean(0); q = {}
for k in pts:
    X = out.pop(f"X_{k}")[::2]; Q = np.round((X - cen) / 2e-5).astype(np.int64); D = np.diff(Q, axis=0, prepend=0); assert np.abs(D).max() < 32767; q[f"X_{k}"] = D.astype(np.int16)
T = np.load(fl.PUB["setup"]["3"]["traj"]); H = np.load(A0 + "/scenarios/holdout/obs_T3.npz")
loc = -np.ones(tri.max() + 1, int); loc[sv] = np.arange(len(sv))
np.savez_compressed(A0 + f"/out/viz_t3_{SC}.npz", tri=loc[tri].astype(np.int32), cen=cen, Fo=H["F3"].astype(np.float32), sig3=float(H["sig3"]), tip=T["tips"].astype(np.float32), ax=T["axes"].astype(np.float32), **out, **q)
print("forwards", fl.CNT.n - n0, "new", (fl.CNT.n - n0) - (fl.CNT.cached - c0), "size", os.path.getsize(A0 + f"/out/viz_t3_{SC}.npz"))
