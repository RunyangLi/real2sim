import os, sys, json, numpy as np
HOME = os.path.expanduser("~/r2s_pokeflex"); sys.argv = ["s5_runs.py", "none"]; sys.path[:0] = [HOME + "/stage5"]
import s5_runs as R5
R4 = R5.R4; R = R5.R
import warp as wp
print("warp", wp.__version__, "KA", R4.KA, "ZETA", R4.ZETA, "DT_T", R4.DT_T, "TAUS", R4.TAUS)
for n in (1, 8):
    s = R4.setup4(n, "g5"); tk = s["tk"]
    print("T%d" % n, "keys", sorted(tk.keys()), "nf", len(s["tips"]), "f0", s["f0"], "f1", s["f1"], "runs", s["runs"], "pnum", s["pnum"], "zf", s["zf"], "lift", round(s["lift"], 6), "P", R5.P_EXP[0], "H", s["H"], "RAD", s["RAD"])
    print("  pose0 R", np.round(s["poses"][0][0], 4).tolist(), "p", np.round(s["poses"][0][1], 5).tolist(), "anchors", sorted(s["anchors"]), "tipz", np.round([s["tips"][:, 2].min(), s["tips"][:, 2].max()], 4), "X0 z", s["X0"][:, 2].min(), s["X0"][:, 2].max())
    v = np.linalg.norm(np.diff(s["tips"], axis=0), axis=1) * 30; print("  max tip speed (30 fps)", round(v.max(), 3), "axes z min", round(s["axes"][:, 2].min(), 4), "tips xy range", np.round(s["tips"][:, :2].min(0), 3), np.round(s["tips"][:, :2].max(0), 3))
dp = R.drop_problem(); st = dp.start[0]
print("D1 start", {k: np.round(np.asarray(v, float), 4).tolist() for k, v in st.items()}, "nf", len(dp.drops[0]["pts"]) - int(st["j0"]), "g_eff", dp.g_eff, "k", dp.k)
