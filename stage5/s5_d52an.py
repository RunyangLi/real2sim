"""Stage 5, 5D.2 summary (CPU): control drop, D2 first contact data vs simulation, the g5 start, and the attitude grid.
    python s5_d52an.py      reads out/an5_drop_d52.json, out/an5_contact_d52.json, out/d2start_g5.json -> out/an5_d52.json"""
import os, sys, json, itertools, numpy as np
from scipy.spatial.transform import Rotation as Rot
HOME = os.path.expanduser("~/r2s_pokeflex"); OUT = HOME + "/stage5/out"; PH = HOME + "/phys"; sys.path[:0] = [PH]


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


A = json.load(open(f"{OUT}/an5_drop_d52.json")); C = json.load(open(f"{OUT}/an5_contact_d52.json")); S = json.load(open(f"{OUT}/d2start_g5.json"))
D = A["data"]["D2"]; cases = {o["case"]["name"]: o for o in A["cases"]}; res = dict(data=dict(v_b=D["v_b"], vh=D["vh_b"], vz=D["vz_b"], w=D["wb_abs"]))
c = cases["control_flat"]; res["control"] = dict(v_b=c["v_b"], vh=c["vh_b"], vz=c["vz_b"], w=c["wb_abs"], pass_=bool(c["vh_b"] <= 0.02))
for k in ("D2_start_s4", "D2_start_g5"):
    o = cases[k]; res[k] = dict(v_b=o["v_b"], vh=o["vh_b"], vz=o["vz_b"], w=o["wb_abs"], dvx=o["v_b"][0] - D["v_b"][0], dvy=o["v_b"][1] - D["v_b"][1], first=C["runs"][f"d52_{k}"]["first"])
res["contact_data"] = C["data"]["D2"]
# attitude change of the g5 start against the stage 4 start, modulo the 24 rotations of a cube
R5 = np.asarray(S["start_g5"]["R"]); R4 = np.asarray(S["start_stage4"]["R"]); best = 1e9
for pm in itertools.permutations(range(3)):
    for sg in itertools.product((1, -1), repeat=3):
        Q = np.eye(3)[:, list(pm)] * np.array(sg)
        if np.linalg.det(Q) > 0:
            best = min(best, float(np.degrees(np.linalg.norm(Rot.from_matrix(R5 @ Q @ R4.T).as_rotvec()))))
res["start_change_mod_cube_deg"] = best
# grid: v_x, v_y against the world rotation offsets about x and y (rotvec of the case)
G = []
for k, o in cases.items():
    if k.startswith("D2g_") or k == "D2_start_g5":
        if k.startswith("D2g_"):
            ax, ay = (float(t[1:]) for t in k[4:].split("_"))
        else:
            ax = ay = 0.0
        G.append((ax, ay, o["v_b"][0], o["v_b"][1], o["vh_b"], o["vz_b"], o["wb_abs"]))
G = np.array(sorted(G)); X = np.c_[np.ones(len(G)), G[:, 0], G[:, 1], G[:, 0] ** 2, G[:, 1] ** 2, G[:, 0] * G[:, 1]]
coef = np.linalg.lstsq(X, G[:, 2], rcond=None)[0]; fit_rms = float(np.sqrt(np.mean((X @ coef - G[:, 2]) ** 2)))
a = np.linspace(-5, 5, 201); AA, BB = np.meshgrid(a, a); VX = coef[0] + coef[1] * AA + coef[2] * BB + coef[3] * AA ** 2 + coef[4] * BB ** 2 + coef[5] * AA * BB
hit = np.abs(VX - D["v_b"][0]) <= 0.005; res["grid"] = dict(rows=G.tolist(), cols=["ax_deg", "ay_deg", "vx", "vy", "vh", "vz", "w"], vx_quad_coef=coef.tolist(), vx_fit_rms=fit_rms,
                                                            vx_range=[float(G[:, 2].min()), float(G[:, 2].max())], data_vx=D["v_b"][0])
if hit.any():
    n = np.hypot(AA, BB); i = np.argmin(np.where(hit, n, np.inf)); res["grid"]["min_offset_deg"] = float(n.flat[i]); res["grid"]["min_offset_axes_deg"] = [float(AA.flat[i]), float(BB.flat[i])]
else:
    res["grid"]["min_offset_deg"] = None
jdump(res, f"{OUT}/an5_d52.json")
print("data v_b", np.round(D["v_b"], 3), "vh %.3f w %.2f" % (D["vh_b"], D["wb_abs"]))
print("control", np.round(c["v_b"], 4), "vh %.4f pass %s" % (c["vh_b"], res["control"]["pass_"]))
for k in ("D2_start_s4", "D2_start_g5"):
    print(k, np.round(res[k]["v_b"], 3), "dvx %.3f dvy %.3f w %.2f" % (res[k]["dvx"], res[k]["dvy"], res[k]["w"]), "first", res[k]["first"])
print("data first", res["contact_data"]); print("start change mod cube %.3f deg" % best)
print("grid vx range", np.round(res["grid"]["vx_range"], 3), "fit rms %.4f" % fit_rms, "min offset", res["grid"]["min_offset_deg"], res["grid"].get("min_offset_axes_deg"))
