"""Stage 5 drop specifications (CPU). Writes out/dspec_NAME.json for s5_runs.py drop5.
    python s5_dspec.py d51a              5D.1: D1, stage 4 best material (M1, sigma_p,eq fixed) at g1 0.40 and 0.20, g5 9 mm, substep cap 8 (stage 4) and uncapped
    python s5_dspec.py d51b MESH CAP     5D.1: the same two materials on MESH (local 4.5 mm refinement at the D1 landing point) with substep cap CAP
    python s5_dspec.py d52pre CAP        5D.2: D2 from the stage 4 and from the g5 start on the g5 9 mm mesh (landing points for the local meshes)
    python s5_dspec.py d52 CAP           5D.2 (meshes of out/d52_meshes.json if present, local 4.5 mm refinement at the D2 landing point, as 5D.1 requires): control drop (flat face down, no spin, no horizontal velocity, D2 height and v_z); D2 from the stage 4
                                         start; D2 from the start refitted on the 5B (g5) flight poses; 5 x 5 attitude grid (-5..5 deg about world x
                                         and y) around the g5 start -> out/d2start_g5.json with the refitted start
Material of every case: M1 of out/spec_a5.json (stage 4 best, H0.6 s4 g2 0), mu_f 0.6 as stage 4; g1 0.20 keeps sigma_p,eq = sigma_p (1 - g1 - g2).
"""
import os, sys, json, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
HOME = os.path.expanduser("~/r2s_pokeflex"); OUT = HOME + "/stage5/out"; PH = HOME + "/phys"; sys.path[:0] = [PH]
import drop_data as DD
from drop_eval import DropProblem
MODE = sys.argv[1]


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


M1 = [c for c in json.load(open(f"{OUT}/spec_a5.json"))["cands"] if c["tag"] == "M1"][0]
SPEQ = M1["hmu"] * (1.0 - M1["g1"] - M1["g2"])


def mat(g1):
    m = {k: v for k, v in M1.items() if k != "tag"}; m["g1"] = g1; m["hmu"] = SPEQ / (1.0 - g1 - m["g2"]); m["mu_f"] = 0.6; return m


if MODE == "d51a":
    cases = [dict(mat(g1), drop=1, mesh="g5", sub_cap=cap, name=f"g{int(round(100 * g1))}_cap{cap}") for g1 in (0.40, 0.20) for cap in (8, 1000)]
    jdump(dict(cases=cases, note="5D.1 numerics: substep cap 8 (stage 4) vs uncapped (1000)"), f"{OUT}/dspec_d51a.json"); print([c["name"] for c in cases])

elif MODE == "d51b":
    key, cap = sys.argv[2], int(sys.argv[3])
    cases = [dict(mat(g1), drop=1, mesh=key, sub_cap=cap, name=f"g{int(round(100 * g1))}_{key}_cap{cap}") for g1 in (0.40, 0.20)]
    jdump(dict(cases=cases, note="5D.1 numerics: local 4.5 mm refinement at the landing point"), f"{OUT}/dspec_d51b.json"); print([c["name"] for c in cases])

elif MODE == "d52pre":
    cap = int(sys.argv[2]); G5s = json.load(open(f"{OUT}/d2start_g5.json"))["start_g5"]; m40 = mat(0.40)
    st5 = dict(c=G5s["c"], v=G5s["v"], R=G5s["R"], w=G5s["w"], j0=G5s["j0"])
    cases = [dict(m40, drop=2, mesh="g5", sub_cap=cap, name="D2_start_s4"), dict(m40, drop=2, mesh="g5", sub_cap=cap, name="D2_start_g5", start=st5)]
    jdump(dict(cases=cases, note="5D.2 on the g5 9 mm mesh: landing points for the local refinement that 5D.1 requires"), f"{OUT}/dspec_d52pre.json"); print([c["name"] for c in cases])

elif MODE == "d52":
    cap = int(sys.argv[2]); dp = DropProblem(f"{PH}/takes/FoamDice_drops.npz", f"{PH}/takes/dice_mesh_u9.npz", f"{PH}/takes/drop_poses.npz", f"{PH}/takes/drop_flight.npz")
    FL = np.load(f"{PH}/takes/drop_flight.npz"); G5 = json.load(open(f"{OUT}/geo5.json")); i = 1; st = dp.start[i]; j0 = int(st["j0"])
    a = [int(m[1]) for m in FL["meta"] if int(m[0]) == i][0]; fr = list(range(a, j0 + 1)); Rs, ts, perms = [], [], []
    for f in fr:
        P_ = G5["poses"][f"D2f{f}"]; R = np.asarray(P_["R"], float)[:, list(P_["perm"])]
        if np.linalg.det(R) < 0:
            R[:, 2] *= -1
        Rs.append(R); ts.append(np.asarray(P_["t"], float)); perms.append(tuple(P_["perm"]))
    Rs = np.array(Rs); ts = np.array(ts)
    # the stage 4 start uses the drop_poses frames; align the g5 body axes with them (pick the sign flip, a symmetry of the box, closest to the old pose)
    Rold = np.asarray(dp.poses[i]["R"][j0], float); best = None
    for pm in ([0, 1, 2],):                                                                        # sign flips only (symmetries of the box)
        for sg in np.array(np.meshgrid([1, -1], [1, -1], [1, -1])).T.reshape(-1, 3):
            Mx = np.eye(3)[:, pm] * sg
            if np.linalg.det(Mx) < 0:
                continue
            d = np.linalg.norm(Rs[-1] @ Mx - Rold)
            if best is None or d < best[0]:
                best = (d, Mx)
    Rs = Rs @ best[1]
    res = lambda x: (DD.flight(x[:3], x[3:], dp.g_eff, dp.k, len(fr))[0] - ts).ravel()
    s = least_squares(res, np.r_[ts[0], (ts[1] - ts[0]) * 60.0]); pos, vel = DD.flight(s.x[:3], s.x[3:], dp.g_eff, dp.k, len(fr))
    R0, w0 = DropProblem._spin_fit(Rs[max(0, len(fr) - 8):])
    old = dict(c=np.asarray(st["c"], float), v=np.asarray(st["v"], float), R=np.asarray(st["R"], float), w=np.asarray(st["w"], float))
    new = dict(c=pos[-1], v=vel[-1], R=R0, w=w0, j0=j0)
    ch = dict(deg=float(np.degrees(np.linalg.norm(Rot.from_matrix(R0 @ old["R"].T).as_rotvec()))), c_mm=(1e3 * (new["c"] - old["c"])).tolist(), v=(new["v"] - old["v"]).tolist(),
              w=(new["w"] - old["w"]).tolist(), fit_rms_mm=float(1e3 * np.sqrt(np.mean(res(s.x) ** 2))), frames=[a, j0], perms_used=sorted(set(perms)), axis_map=best[1])
    jdump(dict(start_g5=new, start_stage4=old, change=ch), f"{OUT}/d2start_g5.json"); print("D2 start g5 vs stage 4:", {k: (np.round(v, 4).tolist() if not isinstance(v, (float, int)) else round(v, 4)) for k, v in ch.items() if k != "axis_map"})
    m40 = mat(0.40); cases = []; MS = json.load(open(f"{OUT}/d52_meshes.json")) if os.path.exists(f"{OUT}/d52_meshes.json") else dict(s4="g5", g5="g5")
    ctl = dict(c=[old["c"][0], old["c"][1], old["c"][2]], v=[0.0, 0.0, float(old["v"][2])], R=np.eye(3).tolist(), w=[0.0, 0.0, 0.0], j0=j0)
    cases.append(dict(m40, drop=2, mesh=MS["g5"], sub_cap=cap, name="control_flat", start=ctl))
    cases.append(dict(m40, drop=2, mesh=MS["s4"], sub_cap=cap, name="D2_start_s4"))
    st5 = dict(c=new["c"].tolist(), v=new["v"].tolist(), R=new["R"].tolist(), w=new["w"].tolist(), j0=j0)
    cases.append(dict(m40, drop=2, mesh=MS["g5"], sub_cap=cap, name="D2_start_g5", start=st5))
    for ax_ in (-5.0, -2.5, 0.0, 2.5, 5.0):
        for ay_ in (-5.0, -2.5, 0.0, 2.5, 5.0):
            if ax_ == 0.0 and ay_ == 0.0:
                continue
            cases.append(dict(m40, drop=2, mesh=MS["g5"], sub_cap=cap, name=f"D2g_x{ax_:+.1f}_y{ay_:+.1f}", start=st5, rotvec=np.radians([ax_, ay_, 0.0]).tolist()))
    jdump(dict(cases=cases, note="5D.2: control drop, D2 stage 4 start, D2 g5 start and the attitude grid (world rotation applied to the g5 start)"), f"{OUT}/dspec_d52.json")
    print(len(cases), "cases")
