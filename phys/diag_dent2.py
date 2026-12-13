"""Radial profile of the top surface at the deepest frame of poke 3: upper envelope of the carried skin (simulation) and of the dataset mesh."""
import glob, os, numpy as np
import physid as PI
import render_lib as RL

P = PI.Problem("takes/FoamDice_T1.npz", "takes/FoamDice_T1_frames.npz", None, None, out="out/agent3", workers=1)
sp = dict(PI.DEFAULT_SIM, fl=0.3, al=2.0); yf = float(np.load("takes/FoamDice_T1.npz")["ext"][0, 1]) * 1e-3
objs = sorted(glob.glob(os.path.expanduser("~/pokeflex_work/data/FoamDice_T1/meshes/*.obj")))
for p in (1, 3):
    X = np.load(P.path(sp, p))["X"].astype(float); i0, i1 = P.runs[p - 1]; tip = P.tk["tip"][i0 : i1 + 1]; k = int(np.argmin(tip[:, 2]))
    S = RL.to_sim(RL.read_obj(objs[i0])[0] * 1e-3, yf); T, W, off, d = RL.embed(S, X[0], P.tri); S2 = RL.carry(X[k], P.tri, T, W, off)
    Sk = RL.to_sim(RL.read_obj(objs[i0 + k])[0] * 1e-3, yf)
    r = lambda Q: np.hypot(Q[:, 0] - tip[k, 0], Q[:, 1] - tip[k, 1]); rs, rk, rn = r(S2), r(Sk), r(X[k])
    print("poke %d deepest (take frame %d), tip at %.0f mm; top-surface height [mm] by distance from the stick axis (upper envelope):" % (p, i0 + k + 1, 1e3 * tip[k, 2]))
    for a, b in ((0, 10), (10, 20), (20, 30), (30, 45), (45, 60), (60, 80)):
        f = lambda z, rr: ("%6.1f" % (1e3 * z[(rr >= a / 1e3) & (rr < b / 1e3)].max())) if ((rr >= a / 1e3) & (rr < b / 1e3)).any() else "   -  "
        print("   r %2d-%2d mm: data %s | sim skin %s | sim nodes %s" % (a, b, f(Sk[:, 2], rk), f(S2[:, 2], rs), f(X[k][:, 2], rn)))
