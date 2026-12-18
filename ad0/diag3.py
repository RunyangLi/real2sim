"""Scenario C (truth geometry): full objective at start, at the two-stage end point and at the truth, with correspondences frozen at the start
state (as the run did) and recomputed at every evaluation. Does the frozen point term anchor the material? -> out/diag3.log / .json"""
import os, sys, time, json
import numpy as np
sys.path[:0] = [os.path.expanduser("~/r2s_pokeflex/ad0")]
import ad_real as AR
G, S, Pb = AR.G, AR.S, AR.Pb
AR.opt["re"] = "6e-3"
f = open(f"{AR.OUT}/diag3.log", "w"); say = AR.say_to(f)
mesh = AR.real_mesh(); pokes, setup = AR.real_pokes(); Pb.FIT_POKES = (0, 1, 2); Pb.HOLD_POKE = 3
E = AR.calibrate_E(mesh, [pokes[0]], setup, AR.TAKE, say); cfg = AR.real_cfg(mesh, setup, E); par = G.Param(mesh["X0"], mesh["T"], mesh["tri"]); th_t = np.array([np.log(cfg["mu"]), cfg["nu"]])
obs = Pb.synth(mesh, cfg, pokes, np.zeros(par.ns), th_t, npts=3000, n_free=10); a = np.zeros(par.ns)
prob = Pb.Problem(mesh, cfg, pokes, obs, AR.SIG_F, AR.SIG_PC, lam=1.0); th0 = np.array([th_t[0] + np.log(1.35), 0.25]); fw0 = prob.sim.forward(par.nodes(a), th0, prob.fit)
pts = [("start", th0), ("two-stage end", np.array([th_t[0] + np.log(1.2257), 0.252])), ("mu x1.2257, nu 0.10", np.array([th_t[0] + np.log(1.2257), 0.10])), ("truth", th_t)]
rows = []
for dyn in (False, True):
    prob.dyn_cor = dyn; prob.update_cor(fw0)
    for name, th in pts:
        t0 = time.time(); o = prob.evaluate(th, a, grad=False)
        rows.append(dict(dyn=dyn, point=name, L=o["L"], LF=o["LF"], Lpc=o["Lpc"], frms=o["frms"]))
        say(f"correspondences {'recomputed' if dyn else 'frozen at start'} | {name:22s}: L {o['L']:10.1f} = force {o['LF']:9.1f} + points {o['Lpc']:10.1f}; force rms {o['frms']:.3f} N ({time.time() - t0:.0f} s)")
json.dump(rows, open(f"{AR.OUT}/diag3.json", "w"), indent=1)
