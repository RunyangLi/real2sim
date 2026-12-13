import re
s = open("unified_sim.py").read()
R = [("tip: wp.vec3d, ax: wp.vec3d, rad: wp.float64, length: wp.float64, vs: wp.vec3d, mu_s: wp.float64,",
      "tip: wp.vec3d, ax: wp.vec3d, rad: wp.float64, length: wp.float64, vs: wp.vec3d, mu_s: wp.float64, mu_sd: wp.float64,"),
     ("            pe = h\n            if pr < h and d > wp.float64(1.0e-9):\n                n = rv / d\n                pe = pr\n",
      "            pe = h\n            mu_c = mu_s + wp.float64(0.0)\n            if pr < h and d > wp.float64(1.0e-9):\n                n = rv / d\n                pe = pr\n                mu_c = mu_sd\n"),
     ("dv = dv - vt * (wp.min(mu_s * an * dt, s) / s)", "dv = dv - vt * (wp.min(mu_c * an * dt, s) / s)"),
     ("def run_poke(self, E, nu, terms, X0, tips, axes, rad=0.010, length=0.19, mu_s=0.5, mu_f=0.3,",
      "def run_poke(self, E, nu, terms, X0, tips, axes, rad=0.010, length=0.19, mu_s=0.5, mu_side=0.0, mu_f=0.3,"),
     ("wp.vec3d(*vel), wp.float64(mu_s), fs, en]", "wp.vec3d(*vel), wp.float64(mu_s), wp.float64(mu_side), fs, en]"),
     ("            (floor: friction mu_f; stick: friction mu_s, relative to the stick velocity)",
      "            (floor: friction mu_f; stick end face: friction mu_s, stick side wall: mu_side, relative to the stick velocity)")]
for a, b in R:
    assert s.count(a) == 1, a; s = s.replace(a, b)
open("unified_sim.py", "w").write(s)
s = open("unified_run.py").read()
R = [('ap.add_argument("--mu_s", type=float, default=0.5)', 'ap.add_argument("--mu_s", type=float, default=0.5); ap.add_argument("--mu_side", type=float, default=0.0)'),
     ("mu_s=a.mu_s, mu_f=a.mu_f, wc=a.wc, settle=a.settle)", "mu_s=a.mu_s, mu_side=a.mu_side, mu_f=a.mu_f, wc=a.wc, settle=a.settle)"),
     ('    runs = split_by_force(tk["F"][:, 2]); f0, f1 = runs[0][0], runs[-1][1]\n',
      '    runs = split_by_force(tk["F"][:, 2]); pnum = list(range(1, len(runs) + 1)); skipped = []\n'
      '    if runs[0][0] == 0 and (tk["F"][0, 2] - np.median(tk["F"][:, 2]) > 2.0 or tk["tip"][0, 2] < tk["top"][0] + 0.002):\n'
      '        skipped = [runs.pop(0)]; pnum.pop(0)                         # the take starts during this poke: no rest frame, no baseline\n'
      '    f0, f1 = runs[0][0], runs[-1][1]\n'),
     ('        res.append(dict(poke=p + 1, ', '        res.append(dict(poke=pnum[p], '),
     ('    out["takes"][n] = dict(f0=int(f0), f1=int(f1), ', '    out["takes"][n] = dict(f0=int(f0), f1=int(f1), skipped=[[int(u), int(w)] for u, w in skipped], '),
     ('    print("T%d: frames %d..%d of %d, %d pokes, start', '    print("T%d: frames %d..%d of %d, %d pokes (skipped %s), start'),
     ('        n, f0, f1, len(tk["F"]), len(runs), 1e3 * rms0,', '        n, f0, f1, len(tk["F"]), len(runs), skipped, 1e3 * rms0,')]
for a, b in R:
    assert s.count(a) == 1, a; s = s.replace(a, b)
open("unified_run.py", "w").write(s)
print("patched")
