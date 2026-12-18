"""Scenario C start point (truth geometry, mu x1.35, nu 0.25), the three fitted pokes: adjoint gradient of the force misfit in (log mu, nu) vs
central differences at h = 1e-3 and 1e-2. -> out/diag5.log"""
import os, sys, time
import numpy as np
sys.path[:0] = [os.path.expanduser("~/r2s_pokeflex/ad0")]
import ad_real as AR
G, S, Pb = AR.G, AR.S, AR.Pb
AR.opt["re"] = "6e-3"
f = open(f"{AR.OUT}/diag5.log", "w"); say = AR.say_to(f)
mesh = AR.real_mesh(); pokes, setup = AR.real_pokes(); fit = [pokes[i] for i in (0, 1, 2)]; E = 159374.0; cfg = AR.real_cfg(mesh, setup, E)
th_t = np.array([np.log(cfg["mu"]), cfg["nu"]]); sim = S.Sim(mesh, cfg); X = mesh["X0"]; Ft = sim.forward(X, th_t, fit)["F"]
th0 = np.array([th_t[0] + np.log(1.35), 0.25])


def LF(th, grad=False):
    fw = sim.forward(X, th, fit); r = [a[1:] - b[1:] for a, b in zip(fw["F"], Ft)]; L = 0.5 * sum(float(q @ q) for q in r) / AR.SIG_F ** 2
    if not grad:
        return L
    sF = [np.r_[0.0, q / AR.SIG_F ** 2] for q in r]; g = sim.backward(fw, fit, sF, [np.zeros((len(x),) + x.shape[1:]) for x in fw["xs"]], np.zeros_like(fw["xs_settle"]))
    return L, g["gtheta"]


t0 = time.time(); L0, g = LF(th0, True); say(f"start: L_F {L0:.1f}; adjoint gradient d/dlog mu {g[0]:.4e}, d/dnu {g[1]:.4e} ({time.time() - t0:.0f} s)")
for i, name in enumerate(("log mu", "nu")):
    for h in (1e-3, 1e-2):
        e = np.zeros(2); e[i] = h; fd = (LF(th0 + e) - LF(th0 - e)) / (2 * h); say(f"   {name}: h {h:.0e}: FD {fd: .4e}  (AD/FD {g[i] / fd:.4f})")
