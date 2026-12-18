"""Forward-only scan of the force misfit for scenario C (truth geometry) along mu and nu: is L(theta) smooth and monotone at the optimiser's scale?
Force misfit against the clean truth forces of the fitted pokes (noise adds a constant). -> out/scan_C.log / .json"""
import os, sys, time, json
import numpy as np
sys.path[:0] = [os.path.expanduser("~/r2s_pokeflex/ad0")]
import ad_real as AR
G, S, Pb = AR.G, AR.S, AR.Pb
AR.opt["re"] = "6e-3"
f = open(f"{AR.OUT}/scan_C.log", "w"); say = AR.say_to(f)
mesh = AR.real_mesh(); pokes, setup = AR.real_pokes(); fit = [pokes[i] for i in (0, 1, 2)]
E = AR.calibrate_E(mesh, [pokes[0]], setup, AR.TAKE, say); cfg = AR.real_cfg(mesh, setup, E); th_t = np.array([np.log(cfg["mu"]), cfg["nu"]])
sim = S.Sim(mesh, cfg); X = mesh["X0"]; t0 = time.time(); Ft = sim.forward(X, th_t, fit)["F"]; say(f"truth forward {time.time() - t0:.0f} s; peaks {[round(float(q.max()), 2) for q in Ft]} N")
rows = []
pts = [(m, 0.25) for m in (1.35, 1.2257, 1.15, 1.10, 1.05, 1.0, 0.95)] + [(1.0, nu) for nu in (0.10, 0.18, 0.32)] + [(1.2257, nu) for nu in (0.10, 0.18)]
for m, nu in pts:
    th = np.array([th_t[0] + np.log(m), nu]); F = sim.forward(X, th, fit)["F"]; r = np.concatenate([a[1:] - b[1:] for a, b in zip(F, Ft)])
    LF = 0.5 * float(r @ r) / AR.SIG_F ** 2; rows.append(dict(mu_factor=m, nu=nu, LF=LF, frms=float(np.sqrt((r ** 2).mean())), peaks=[float(q.max()) for q in F]))
    say(f"mu x{m:.4f} nu {nu:.2f}: force misfit L {LF:12.1f}, rms {rows[-1]['frms']:.3f} N, peaks {[round(p, 2) for p in rows[-1]['peaks']]}")
json.dump(rows, open(f"{AR.OUT}/scan_C.json", "w"), indent=1)
