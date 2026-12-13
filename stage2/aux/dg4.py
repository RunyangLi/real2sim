import numpy as np, sys, json
sys.path[:0] = ["/home/lirunyang/r2s_pokeflex/phys", "/home/lirunyang/r2s_pokeflex/stage1", "/home/lirunyang/r2s_pokeflex/stage2"]
import unified_sim as US, s2_var as S2V
O = "/home/lirunyang/r2s_pokeflex/stage2/out/"; res = {}
log = {e["case"]: e for e in json.load(open(O + "runs_cal.json"))}
for tag in ("cal_u9_prod", "cal_u9_prod_dtA", "cal_u9_area_0", "cal_u9_area_1", "cal_u9_area_2", "cal_u9_area_3", "cal_u9_area_4", "cal_u9_area_k110", "cal_u9_area_k115", "cal_u9_area_k120", "cal_u9_area_fw", "cal_u9_area_pk"):
    Z = np.load(O + tag + ".npz"); V, T, tri = Z["V"], Z["T"], Z["tri"]; sim = US.UniSim(V, T, 0.140, device="cpu", tri=tri); m = sim.masses(); A = S2V.node_area_all(sim)
    kA = log[tag]["settings"].get("kA"); w0, w1 = map(int, Z["win"]); F = Z["F"][w0:w1 + 1, 2]; kp = int(np.argmax(F)); X = Z["Xw"][kp].astype(float); tp = Z["tips"][w0 + kp]; ax = Z["axes"][w0 + kp]
    q = X - tp; h = q @ ax; rv = q - np.outer(h, ax); d = np.linalg.norm(rv, axis=1); ins = (h > 0) & (h < 0.19) & (d < 0.01); pr = 0.01 - d
    end = ins & ~((pr < h) & (d > 1e-9)); pe = np.where(end, h, pr); k = m * 4e8 if kA is None else kA * A; fe = (k * pe)[end]
    res[tag] = dict(kA=kA, dt=float(Z["dt"]), peak=float(F.max()), pen_max_mm=1e3 * float(Z["rec"][:, 15].max()), pen_fw_peak_mm=1e3 * float((pe[end] * fe).sum() / fe.sum()),
                    pen_max_peak_mm=1e3 * float(pe[end].max()), n_end=int(end.sum()), n_side=int((ins & ~end).sum()), end_axial_N=float(Z["rec"][kp, 2]), side_axial_N=float(Z["rec"][kp, 8]))
    r = res[tag]; print("%-16s kA %-10s dt %.4e peak %7.2f penmax %.3f pen_fw %.3f pen_max@pk %.3f end %d side %d" % (tag, "%.3g" % kA if kA else "prod", r["dt"], r["peak"], r["pen_max_mm"], r["pen_fw_peak_mm"], r["pen_max_peak_mm"], r["n_end"], r["n_side"]))
json.dump(res, open(O + "cal_diag.json", "w"), indent=1)
