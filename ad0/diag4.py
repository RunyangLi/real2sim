"""Rigid motion of the die during the fitted pokes (truth model): centroid drift and rotation relative to the settled state, for two friction
regularisation scales eps_v. -> out/diag4.log"""
import os, sys, time
import numpy as np
sys.path[:0] = [os.path.expanduser("~/r2s_pokeflex/ad0")]
import ad_real as AR
G, S, Pb = AR.G, AR.S, AR.Pb
f = open(f"{AR.OUT}/diag4.log", "w"); say = AR.say_to(f)
mesh = AR.real_mesh(); pokes, setup = AR.real_pokes(); X = mesh["X0"]; E = 159374.0


def rot_deg(A, B):
    ca, cb = A.mean(0), B.mean(0); U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb)); d = np.sign(np.linalg.det(U @ Vt)); R = (U @ np.diag([1.0, 1.0, d]) @ Vt).T
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


for eps in (1e-3, 1e-4):
    AR.opt["re"] = "6e-3"; AR.opt["eps_v"] = str(eps); cfg = AR.real_cfg(mesh, setup, E); th = np.array([np.log(cfg["mu"]), cfg["nu"]]); t0 = time.time()
    fw = S.Sim(mesh, cfg).forward(X, th, pokes[:3]); xs0 = fw["xs_settle"]; c0 = xs0.mean(0)
    for p in range(3):
        dr = [1e3 * np.linalg.norm(x.mean(0)[:2] - c0[:2]) for x in fw["xs"][p]]; rt = [rot_deg(xs0, x) for x in fw["xs"][p]]
        say(f"eps_v {eps:.0e} poke {p + 1}: peak force {fw['F'][p].max():6.2f} N; horizontal centroid drift max {max(dr):.3f} mm, at end {dr[-1]:.3f} mm; rotation max {max(rt):.3f} deg, at end {rt[-1]:.3f} deg")
    say(f"   ({time.time() - t0:.0f} s)")
