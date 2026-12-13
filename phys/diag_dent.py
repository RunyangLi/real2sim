"""Why does the rendered simulation show no dent? Compare simulated surface nodes, the carried skin and the dataset mesh near the stick axis."""
import glob, os, numpy as np
import physid as PI
import render_lib as RL

P = PI.Problem("takes/FoamDice_T1.npz", "takes/FoamDice_T1_frames.npz", None, None, out="out/agent3", workers=1)
sp = dict(PI.DEFAULT_SIM, fl=0.3, al=2.0); yf = float(np.load("takes/FoamDice_T1.npz")["ext"][0, 1]) * 1e-3
objs = sorted(glob.glob(os.path.expanduser("~/pokeflex_work/data/FoamDice_T1/meshes/*.obj")))
for p in (1, 3):
    X = np.load(P.path(sp, p))["X"].astype(float); i0, i1 = P.runs[p - 1]; tip = P.tk["tip"][i0 : i1 + 1]; k = int(np.argmin(tip[:, 2]))
    ax = lambda Q: np.hypot(Q[:, 0] - tip[k, 0], Q[:, 1] - tip[k, 1]) < 0.03
    nr = ax(X[0]); disp = np.linalg.norm(X[k] - X[0], axis=1)
    print("poke %d: %d frames, deepest frame %d (take frame %d), tip z %.1f mm; sim nodes within 30 mm of the axis: %d, z at rest %.1f..%.1f, at deepest %.1f..%.1f mm; "
          "largest node displacement %.1f mm" % (p, len(X), k, i0 + k + 1, 1e3 * tip[k, 2], nr.sum(), 1e3 * X[0][nr, 2].min(), 1e3 * X[0][nr, 2].max(),
                                                 1e3 * X[k][nr, 2].min(), 1e3 * X[k][nr, 2].max(), 1e3 * disp.max()))
    S = RL.to_sim(RL.read_obj(objs[i0])[0] * 1e-3, yf); T, W, off, d = RL.embed(S, X[0], P.tri); S2 = RL.carry(X[k], P.tri, T, W, off); ns = ax(S)
    Sk = RL.to_sim(RL.read_obj(objs[i0 + k])[0] * 1e-3, yf); nk = ax(Sk)
    print("   skin near the axis: z at rest %.1f..%.1f, carried to the deepest frame %.1f..%.1f mm; dataset mesh at the deepest frame %.1f..%.1f mm" % (
        1e3 * S[ns, 2].min(), 1e3 * S[ns, 2].max(), 1e3 * S2[ns, 2].min(), 1e3 * S2[ns, 2].max(), 1e3 * Sk[nk, 2].min(), 1e3 * Sk[nk, 2].max()))
    print("   sim node bounding box at rest %s, tip xy %s, sim centre xy %s" % (np.round(1e3 * np.r_[X[0].min(0), X[0].max(0)], 0), np.round(1e3 * tip[k, :2], 0),
                                                                          np.round(1e3 * X[0].mean(0)[:2], 0)))
    print("   dataset bbox at rest %s" % np.round(1e3 * np.r_[S.min(0), S.max(0)], 0))
