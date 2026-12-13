import numpy as np, vr, sys
exec(open('t_vr2.py').read().split("steps = dict")[0])
th["dz0"] = 0.0; th["dzf"] = 0.0; L0 = vr.run_loss(pb, th, obs)[0]
for key in ("dz0", "dzf"):
    for st in (2e-8, -2e-8):
        tp = dict(th); tp[key] += st; print("one-sided fd", key, st, (vr.run_loss(pb, tp, obs)[0] - L0) / st)
