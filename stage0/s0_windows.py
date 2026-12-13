"""Per-window-variant post-impact spin for measured and simulated (truth) drops, to see which variants are outliers."""
import os, sys, numpy as np
sys.path.insert(0, os.path.expanduser("~/r2s_pokeflex/stage0"))
exec(open(os.path.expanduser("~/r2s_pokeflex/stage0/s0_analyze.py")).read().split("# ------------------------------------------------------------------------------------------------ A:")[0])
FL = np.load(f"{PH}/takes/drop_flight.npz")
dp = DropProblem(f"{PH}/takes/FoamDice_drops.npz", f"{PH}/takes/dice_mesh_u9.npz", f"{PH}/takes/drop_poses.npz", f"{PH}/takes/drop_flight.npz")
src = open(os.path.expanduser("~/r2s_pokeflex/stage0/s0_analyze.py")).read()
exec(src[src.index("G, K = dp.g_eff"):src.index("VAR = [")])
for i in range(3):
    j0 = dp.start[i]["j0"]; zf = dp.start[i]["zf"]; Pz = dp.poses[i]; R_d, t_d = Pz["R"], Pz["t"]; low_d = DD.low_point(R_d, t_d, H, RAD) - zf
    st0 = [int(m_[1]) for m_ in FL["meta"] if int(m_[0]) == i][0]
    Z = np.load(f"{OUT}/drop{i}_s1.npz"); Rcat = np.concatenate([R_d[:j0], Z["R"]]); tcat = np.concatenate([t_d[:j0], Z["c"]]); lowc = DD.low_point(Rcat, tcat, H, RAD) - zf
    for thr in (0.02, 0.03, 0.04):
        for nf in (0, 8, 5):
            a = account(R_d, t_d, low_d, thr, nf, start=st0); b = account(Rcat, tcat, lowc, thr, nf, start=st0)
            print("drop %d thr %.2f nfit %d | data win %s |w| %.2f | sim win %s |w| %.2f" % (i + 1, thr, nf, a["win"], a["wb"], b["win"], b["wb"]))
