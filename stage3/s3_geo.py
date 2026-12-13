"""3D.1 (CPU, no simulation): edge length L and edge radius r of the dice from the point clouds, both free.
Rounded-box signed distance (drop_data.rbox_sdf) fitted to the dice points of
  rest frames of the development pokes (frames i0 - 1 and i0 of every poke run: stick above the surface, dice at rest),
  flight frames of D1-D3 (frames of the fitted free-flight segments of drop_flight.npz),
  rest frames at the end of D1-D3 (speed below 0.05 m/s, lowest point within 5 mm of the floor), when there are any.
Two body models: cube (one L, r) and box (three half sizes, r). Motion-blur test on flight frames: size against speed, and the excess of the
body axis closest to the velocity direction against the other two. Output: out/geo3d.json.
T6 and T7 are not read.
"""
import os, sys, json, numpy as np
PH = os.path.expanduser("~/r2s_pokeflex/phys"); OUT = os.path.expanduser("~/r2s_pokeflex/stage3/out"); sys.path.insert(0, PH)
import drop_data as DD
from poke_real import load_take
from poke_obj import split_by_force
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

M9 = np.load(f"{PH}/takes/dice_mesh_u9.npz"); H, RAD = M9["H"].astype(float), float(M9["RAD"])
DEV = (1, 2, 3, 4, 5, 8); FPSD = 60.0


def res(x, pts, R0, mode):
    R = R0 @ Rot.from_rotvec(x[:3]).as_matrix(); h = np.full(3, 0.5 * x[6]) if mode == "cube" else x[6:9]
    return DD.rbox_sdf((pts - x[3:6]) @ R, h, x[-1])


def fit(pts, R0, t0, mode):
    if mode == "cube":
        x0 = np.r_[0, 0, 0, t0, 2 * H.mean(), RAD]; lo = np.r_[[-np.inf] * 6, 0.13, 0.004]; hi = np.r_[[np.inf] * 6, 0.18, 0.075]
    else:
        x0 = np.r_[0, 0, 0, t0, H, RAD]; lo = np.r_[[-np.inf] * 6, 0.065, 0.065, 0.065, 0.004]; hi = np.r_[[np.inf] * 6, 0.09, 0.09, 0.09, 0.075]
    s = least_squares(res, x0, args=(pts, R0, mode), loss="soft_l1", f_scale=0.002, bounds=(lo, hi))
    R = R0 @ Rot.from_rotvec(s.x[:3]).as_matrix(); d = res(s.x, pts, R0, mode)
    try:
        cov = np.linalg.inv(s.jac.T @ s.jac) * np.mean(d ** 2); se = np.sqrt(np.diag(cov))[6:]
    except np.linalg.LinAlgError:
        se = np.full(len(s.x) - 6, np.nan)
    return dict(R=R, t=s.x[3:6], size=s.x[6:-1] if mode == "box" else np.array([s.x[6]]), r=float(s.x[-1]), rms=float(np.sqrt(np.mean(d ** 2))), se=se, n=len(pts))


def summ(v):
    v = np.asarray(v, float)
    return dict(n=int(len(v)), median=float(np.median(v)), mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else None,
                p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)), se_mean=float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None)


rows = []
# ---------------------------------------------------------------------------------------------------------------- poke rest frames
for n in DEV:
    tk = load_take(f"{PH}/takes/FoamDice_T{n}.npz"); pts = np.load(f"{PH}/takes/FoamDice_T{n}_frames.npz")["pts"].astype(float)
    runs = split_by_force(tk["F"][:, 2])
    if runs[0][0] == 0 and (tk["F"][0, 2] - np.median(tk["F"][:, 2]) > 2.0 or tk["tip"][0, 2] < tk["top"][0] + 0.002):
        runs.pop(0)
    frames = sorted({f for i0, _ in runs for f in (i0 - 1, i0) if f >= 0})
    R0, t0, _, _ = DD.init_pose(pts[frames[0]], H, RAD)
    for f in frames:
        R0, t0, _, _ = DD.fit_pose(pts[f], H, RAD, R0, t0)
        a = fit(pts[f], R0, t0, "cube"); b = fit(pts[f], R0, t0, "box")
        rows.append(dict(src="poke_rest", take=n, frame=f, L=float(a["size"][0]), r=a["r"], rms=a["rms"], se_L=float(a["se"][0]), se_r=float(a["se"][1]),
                         box_h=b["size"].tolist(), box_r=b["r"], npts=a["n"], speed=0.0))
    print("T", n, len(frames), "frames", flush=True)

# ---------------------------------------------------------------------------------------------------------------- drops
drops = DD.load_drops(f"{PH}/takes/FoamDice_drops.npz"); Pz = np.load(f"{PH}/takes/drop_poses.npz"); FL = np.load(f"{PH}/takes/drop_flight.npz")
for i, dr in enumerate(drops):
    R_, t_, low = Pz[f"R{i}"], Pz[f"t{i}"], Pz[f"low{i}"]; nfr = len(t_)
    vel = np.gradient(t_, axis=0) * FPSD; spd = np.linalg.norm(vel, axis=1)
    fl = sorted({f for m in FL["meta"] if int(m[0]) == i for f in range(int(m[1]), int(m[2]) + 1)})
    zf = float(FL["zf"][i]) if "zf" in FL.files else 0.0
    rest = [f for f in range(nfr) if spd[f] < 0.05 and low[f] - zf < 0.005 and f not in fl]
    for src, frames in (("drop_flight", fl), ("drop_rest", rest)):
        for f in frames:
            a = fit(dr["pts"][f], R_[f], t_[f], "cube"); b = fit(dr["pts"][f], R_[f], t_[f], "box")
            vb = b["R"].T @ vel[f]; ax = int(np.argmax(np.abs(vb))) if spd[f] > 0 else -1
            rows.append(dict(src=src, drop=i + 1, frame=f, L=float(a["size"][0]), r=a["r"], rms=a["rms"], se_L=float(a["se"][0]), se_r=float(a["se"][1]),
                             box_h=b["size"].tolist(), box_r=b["r"], npts=a["n"], speed=float(spd[f]), vel_axis=ax,
                             along_minus_other_mm=float(1e3 * 2 * (b["size"][ax] - np.mean([b["size"][k] for k in range(3) if k != ax]))) if ax >= 0 else None))
    print("D", i + 1, len(fl), "flight", len(rest), "rest", flush=True)

res_ = dict(paper_L_mm=155.0, mesh=dict(H_mm=(1e3 * H).tolist(), L_mm=(2e3 * H).tolist(), RAD_mm=1e3 * RAD), rows=rows, summary={})
for src in ("poke_rest", "drop_flight", "drop_rest"):
    R = [r for r in rows if r["src"] == src]
    if not R:
        continue
    res_["summary"][src] = dict(L_mm=summ([1e3 * r["L"] for r in R]), r_mm=summ([1e3 * r["r"] for r in R]), rms_mm=summ([1e3 * r["rms"] for r in R]),
                                se_L_mm_median=float(np.median([1e3 * r["se_L"] for r in R])), se_r_mm_median=float(np.median([1e3 * r["se_r"] for r in R])),
                                box_L_mm=[summ([2e3 * r["box_h"][k] for r in R]) for k in range(3)])
    if src == "drop_flight":
        sp = np.array([r["speed"] for r in R]); L = np.array([1e3 * r["L"] for r in R]); A = np.c_[np.ones(len(sp)), sp]
        coef, *_ = np.linalg.lstsq(A, L, rcond=None); rr = np.corrcoef(sp, L)[0, 1]
        an = [r["along_minus_other_mm"] for r in R if r["along_minus_other_mm"] is not None]
        res_["summary"][src].update(L_vs_speed=dict(intercept_mm=float(coef[0]), slope_mm_per_mps=float(coef[1]), corr=float(rr), speed=summ(sp)),
                                    along_velocity_excess_mm=summ(an))
    for d in (1, 2, 3):
        Rd = [r for r in R if r.get("drop") == d]
        if Rd:
            res_["summary"][f"{src}_D{d}"] = dict(L_mm=summ([1e3 * r["L"] for r in Rd]), r_mm=summ([1e3 * r["r"] for r in Rd]))
json.dump(res_, open(f"{OUT}/geo3d.json", "w"), indent=1, default=float)
for k, v in res_["summary"].items():
    print(k, "L", round(v["L_mm"]["median"], 1), (round(v["L_mm"]["p10"], 1), round(v["L_mm"]["p90"], 1)), "r", round(v["r_mm"]["median"], 1),
          (round(v["r_mm"]["p10"], 1), round(v["r_mm"]["p90"], 1)), "n", v["L_mm"]["n"], {kk: vv for kk, vv in v.items() if kk in ("L_vs_speed", "along_velocity_excess_mm")})
