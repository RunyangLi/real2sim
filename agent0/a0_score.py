"""agent0 scoring. The only code (with a0_scen.py and a0_selfcheck.py) that reads scenarios/secret.
    python a0_score.py TAG [TAG ...]   -> out/TAG/score.json and a line per tag"""
import os, sys, json, numpy as np
from a0_common import *
import a0_geom as G
SEC = SCEN + "/secret"; CAND = ("hmu", "ha", "hh", "hs", "g1")


def truth():
    t = json.load(open(SEC + "/truth.json")); Z = np.load(t["mesh_truth"]); t["V"] = Z["V"]; t["T"] = Z["T"]; t["tri"] = Z["tri"]; return t


def surface_error(V, Vt, tri):
    """Best rigid alignment (corresponding surface nodes), then distance of the estimated surface nodes to the true surface."""
    sv = np.unique(tri); A, B = V[sv], Vt[sv]; ca, cb = A.mean(0), B.mean(0); U, _, Wt = np.linalg.svd((B - cb).T @ (A - ca)); Rm = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Wt))]) @ Wt
    d = G.Surf(Vt, tri).closest((A - ca) @ Rm.T + cb)[0]; return 1e3 * float(np.sqrt((d ** 2).mean())), 1e3 * float(np.abs(d).max())


def top_height(X, tri, xy):
    """Height of the upper surface above the point xy (vertical line through the triangles)."""
    A, B, C = X[tri[:, 0]], X[tri[:, 1]], X[tri[:, 2]]; v0 = B[:, :2] - A[:, :2]; v1 = C[:, :2] - A[:, :2]; v2 = xy - A[:, :2]; den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]; den = np.where(np.abs(den) < 1e-18, 1e-18, den)
    u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den; v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den; m = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
    return float((A[m, 2] + u[m] * (B[m, 2] - A[m, 2]) + v[m] * (C[m, 2] - A[m, 2])).max()) if m.any() else np.nan


def score(tag):
    r = json.load(open(f"{A0}/out/{tag}/result.json")); t = truth(); V = np.load(r["shape"]); sc = r["scenario"]; rms, mx = surface_error(V, t["V"], t["tri"]); V0 = np.load(f"{SCEN}/{sc}/mesh_init.npy"); rms0, _ = surface_error(V0, t["V"], t["tri"])
    dh = []
    for n in ("1", "2"):
        tr = np.load(f"{SEC}/traj_T{n}.npz"); st = t["setup"][n]; Xt = t["V"] @ np.array(st["R"]).T + np.array(st["t"]); Xt[:, 2] -= Xt[:, 2].min(); p = r["poses"][n]; Xe = V @ np.array(p["R"]).T + np.array(p["t"]); Xe[:, 2] -= Xe[:, 2].min()
        for i0, i1 in st["runs"]:
            xy = tr["tips"][i0][:2]; dh.append(1e3 * (top_height(Xe, t["tri"], xy) - top_height(Xt, t["tri"], xy)))
    mt = t["mat_truth"]; mat = {p: dict(est=r["mat"][p], truth=mt[p], rel_err=r["mat"][p] / mt[p] - 1, init_rel_err=r["mat_init"][p] / mt[p] - 1, free=p in r["free"],
                                    inside=(bool(r["intervals"][p]["lo"] <= mt[p] <= r["intervals"][p]["hi"]) if p in r["intervals"] else None),
                                    lo=r["intervals"].get(p, {}).get("lo"), hi=r["intervals"].get(p, {}).get("hi")) for p in CAND}
    emb = dict(A="geometry", B="geometry+rod", C="none")[sc]; rod_true = t["rod_shift_B_m"] if sc == "B" else 0.0
    found = dict(geometry_fitted=bool(r["geometry"] is not None), released=r["released"], unlock_adopted=len(r["geom_changes"]), rod_est_m=r["align"]["rod"], rod_expected_m=-rod_true)
    correct = bool((("rod" in r["released"]) == (sc == "B")) and not [a for a in r["released"] if a != "rod"])
    out = dict(tag=tag, scenario=sc, embedded=emb, surf_rms_mm=rms, surf_max_mm=mx, surf_rms_init_mm=rms0, top_height_err_mm=dh, top_height_err_rms_mm=float(np.sqrt(np.nanmean(np.square(dh)))), material=mat,
               holdout_force_rms_N=r["holdout"]["force_rms_N"], attribution_found=found, alignment_class_correct=correct, wrong_geometry_change=bool(sc == "C" and rms - rms0 > 0.2),
               forwards=r["forwards"], forwards_cached=r["forwards_cached"], gpu_s=r["gpu_s"], wall_s=r["wall_s"], lock_forced=r["lock_forced"], llm=r.get("llm"))
    jdump(out, f"{A0}/out/{tag}/score.json"); return out


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        o = score(tag); print(tag, "surf rms %.3f (init %.3f) mm | top err rms %.3f mm | T3 force rms %.3f N | " % (o["surf_rms_mm"], o["surf_rms_init_mm"], o["top_height_err_rms_mm"], o["holdout_force_rms_N"]),
                              {p: (round(v["rel_err"], 3), v["inside"]) for p, v in o["material"].items()}, "| released", o["attribution_found"]["released"], "| fwd", o["forwards"])
