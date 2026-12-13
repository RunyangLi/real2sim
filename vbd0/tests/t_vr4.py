import numpy as np, vr, sys
src = open('t_vr2.py').read().split("steps = dict")[0]
for name, rep in (("base", {}), ("nofric", {"cp=dict(rad=0.012)": "cp=dict(rad=0.012, mu_f=0.0, mu_s=0.0)"}), ("nosettle", {"settle=0.05": "settle=0.0"}), ("nodamp", {"settle=0.05": "settle=0.05, settle_damp=0.0"}),
                  ("noprony_nohyst", {"H=0.6": "H=1.0", "g1=0.4": "g1=0.0", "H=0.5": "H=1.0"})):
    s2 = src
    for a, b in rep.items():
        assert a in s2; s2 = s2.replace(a, b)
    s2 = "\n".join(l for l in s2.split("\n") if not l.startswith("print"))
    exec(s2.replace('print("loss at init"', 'pass; ("loss at init"'))
    th["dz0"] = 0.0; th["dzf"] = 0.0
    g, _, lam = vr.adjoint(pb, th, obs, r, dict(dz0=1e-9, dzf=1e-9)); out = [name, "adj", round(g["dz0"], 3), round(g["dzf"], 3), "fd"]
    for key in ("dz0", "dzf"):
        st = 2e-8; tp = dict(th); tm = dict(th); tp[key] += st; tm[key] -= st; out.append(round((vr.run_loss(pb, tp, obs)[0] - vr.run_loss(pb, tm, obs)[0]) / (2 * st), 3))
    print(*out)
