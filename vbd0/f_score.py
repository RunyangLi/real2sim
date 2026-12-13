"""vbd0 F/A scoring: the only flow script that reads vbd0/scenarios/secret (and, through g_score, agent0's truth mesh). python f_score.py TAG... -> out/TAG/score.json"""
import os, sys, json, numpy as np
from v_common import *
import g_score as GS
TS = json.load(open(A0 + "/scenarios/secret/truth.json")); PT = TS["p_truth"]; NAMES = ("sig_eq", "ep", "H", "s", "g1")


def score(tag):
    d = f"{A0}/out/{tag}"; r = json.load(open(d + "/result.json")); V = np.load(d + "/shape_final.npy"); gdir = r["shape"]["g_dir"]; g = json.load(open(gdir + "/result.json")); gs = json.load(open(gdir + "/score.json"))
    surf = GS.err_agent0(V); dh = []
    for n in ("1", "2"):
        tr = np.load(f"{GS.SEC}/traj_T{n}.npz"); s = GS.t["setup"][n]; Xt = GS.Vt @ np.array(s["R"]).T + np.array(s["t"]); Xt[:, 2] -= Xt[:, 2].min(); p = g["poses"][n]; Xe = V @ np.array(p["R"]).T + np.array(p["t"]); Xe[:, 2] -= Xe[:, 2].min()
        for i0, i1 in s["runs"]:
            xy = tr["tips"][i0][:2]; dh.append(1e3 * (GS.top_height(Xe, xy) - GS.top_height(Xt, xy)))
    err = {k: r["final"][k] / PT[k] - 1.0 for k in NAMES}; inn = {k: bool(r["interval"][k]["lo"] <= PT[k] <= r["interval"][k]["hi"]) for k in r["free"]}
    inn0 = {k: bool(r["interval_data_only"][k]["lo"] <= PT[k] <= r["interval_data_only"][k]["hi"]) for k in r["free"]}; g_rms = gs["levels"]["adopted"]["agent0"][0]
    o = dict(tag=tag, scenario=r["scenario"], policy=r["policy"], surf_rms_mm=surf[0], surf_max_mm=surf[1], g_surf_rms_mm=g_rms, top_height_err_mm=dh, top_height_err_rms_mm=float(np.sqrt(np.nanmean(np.square(dh)))),
             err_rel=err, in_interval=inn, in_interval_data_only=inn0, t3_ratio=r["t3"]["ratio"], t3_rms_N=r["t3"]["rms"], conflict_reported=bool(r["conflict"]), align=r["align"], released=r["released"], geo_change_mm=r["geo_change_mm"],
             forwards=r["forwards"], new_forwards=r["new_forwards"], gpu_s=r["gpu_s"])
    if r["scenario"] == "A":
        o["judge"] = dict(surf=bool(surf[0] <= g_rms + 0.1), sig_eq=bool(abs(err["sig_eq"]) <= 0.05), H=bool(abs(err["H"]) <= 0.10), intervals=bool(all(inn.values())), t3=bool(r["t3"]["ratio"] <= 1.5))
    else:
        o["judge"] = dict(geometry=bool(surf[0] <= 0.2), no_conflict=not bool(r["conflict"]))
    o["pass"] = bool(all(o["judge"].values())); jdump(o, d + "/score.json"); return o


if __name__ == "__main__":
    pidlog(os.getpid(), "f_score")
    for tag in sys.argv[1:]:
        o = score(tag); print(tag, "surf", round(o["surf_rms_mm"], 3), "(G", round(o["g_surf_rms_mm"], 3), ") top", round(o["top_height_err_rms_mm"], 3), "| err%", {k: round(100 * v, 1) for k, v in o["err_rel"].items()},
                              "| in", o["in_interval"], "| T3", round(o["t3_ratio"], 2), "| conflict", o["conflict_reported"], "| judge", o["judge"], "pass", o["pass"])
