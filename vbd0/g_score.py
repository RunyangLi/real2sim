"""vbd0 G scoring: the only G script that reads the truth (agent0/scenarios/secret). python g_score.py TAG...
Surface error as agent0 (rigid alignment of corresponding surface nodes, then node distance to the true surface) and, in addition, after an ICP alignment
(point-to-surface, both directions averaged); top-height error at the poke points as agent0."""
import os, sys, json, numpy as np
from v_common import *
import g_geom as G
SEC = HOME + "/agent0/scenarios/secret"; t = json.load(open(SEC + "/truth.json")); Z = np.load(t["mesh_truth"]); Vt, tri = Z["V"], Z["tri"]; sv = np.unique(tri)


def kab(A, B):
    ca, cb = A.mean(0), B.mean(0); U, _, Wt = np.linalg.svd((B - cb).T @ (A - ca)); Rm = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Wt))]) @ Wt; return Rm, cb - ca @ Rm.T


def err_agent0(V):
    R, tt = kab(V[sv], Vt[sv]); d = G.Surf(Vt, tri).closest(V[sv] @ R.T + tt)[0]; return 1e3 * float(np.sqrt((d ** 2).mean())), 1e3 * float(np.abs(d).max())


def err_icp(V):
    st = G.Surf(Vt, tri); R, tt = kab(V[sv], Vt[sv]); R, tt, d1 = G.fit_pose(st, V[sv], R.T, -tt @ R, 1e-3, iters=30)                     # pose of the truth surface that best explains the estimated nodes
    se = G.Surf(V, tri); d2 = se.closest((Vt[sv] @ R.T + tt))[0]; return 1e3 * float(np.sqrt(0.5 * ((d1 ** 2).mean() + (d2 ** 2).mean()))), 1e3 * float(max(np.abs(d1).max(), np.abs(d2).max()))


def top_height(X, xy):
    A, B, C = X[tri[:, 0]], X[tri[:, 1]], X[tri[:, 2]]; v0 = B[:, :2] - A[:, :2]; v1 = C[:, :2] - A[:, :2]; v2 = xy - A[:, :2]; den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]; den = np.where(np.abs(den) < 1e-18, 1e-18, den)
    u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den; v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den; m = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
    return float((A[m, 2] + u[m] * (B[m, 2] - A[m, 2]) + v[m] * (C[m, 2] - A[m, 2])).max()) if m.any() else np.nan


def score(tag):
    d = f"{A0}/out/{tag}"; r = json.load(open(d + "/result.json")); sc = r["scenario"]; V0 = np.load(f"{HOME}/agent0/scenarios/{sc}/mesh_init.npy"); out = dict(tag=tag, scenario=sc, adopted=r["adopted"], lock_pass=r["lock_pass"], init=dict(agent0=err_agent0(V0), icp=err_icp(V0)), levels={})
    for name, fn in [("adopted", "shape.npy")] + [(f"level{l}", f"shape_level{l}.npy") for l in (1, 2, 3)]:
        V = np.load(f"{d}/{fn}"); out["levels"][name] = dict(agent0=err_agent0(V), icp=err_icp(V))
    V = np.load(d + "/shape.npy"); dh = []
    for n in ("1", "2"):
        tr = np.load(f"{SEC}/traj_T{n}.npz"); s = t["setup"][n]; Xt = Vt @ np.array(s["R"]).T + np.array(s["t"]); Xt[:, 2] -= Xt[:, 2].min(); p = r["poses"][n]; Xe = V @ np.array(p["R"]).T + np.array(p["t"]); Xe[:, 2] -= Xe[:, 2].min()
        for i0, i1 in s["runs"]:
            xy = tr["tips"][i0][:2]; dh.append(1e3 * (top_height(Xe, xy) - top_height(Xt, xy)))
    out["top_height_err_mm"] = dh; out["top_height_err_rms_mm"] = float(np.sqrt(np.nanmean(np.square(dh)))); jdump(out, d + "/score.json"); return out


if __name__ == "__main__":
    pidlog(os.getpid(), "g_score")
    for tag in sys.argv[1:]:
        o = score(tag); print(tag, "adopted", o["adopted"], "lock", o["lock_pass"], "| init", [round(x, 3) for x in o["init"]["agent0"]], "|", {k: ([round(x, 3) for x in v["agent0"]], [round(x, 3) for x in v["icp"]]) for k, v in o["levels"].items()}, "| top", round(o["top_height_err_rms_mm"], 3))
