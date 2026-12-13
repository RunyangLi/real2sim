import json, numpy as np
d = json.load(open("out/an_dcv_gm.json")); g = json.load(open("out/drop_geo.json")); c0 = [c for c in g["cases"] if c["name"] == "D1_u9"][0]
g1 = d["best"]["g1"]; mu_eq = c0["mu_eq"]
cands = [dict(tag="g1_0.3", ha=c0["ha"], g1=0.3, g2=c0["g2"], hmu=mu_eq / 0.7)]
if abs(g1 - 0.3) > 1e-9:
    cands.append(dict(tag=f"g1_{g1:g}", ha=c0["ha"], g1=g1, g2=c0["g2"], hmu=mu_eq / (1 - g1)))
json.dump(dict(cands=cands, note="T1 poke 3 regression: final (g1, mu0) next to g1 = 0.3, same mu_eq"), open("out/reg_final.json", "w"), indent=1); print(cands)
cv = json.load(open("out/an_cv_c9b.json")); C = cv["cands"]; spec = json.load(open("out/grid_c9b.json")); hm = {c["tag"]: c["hmu"] for c in spec["cands"]}
mu = {(C[t]["ha"], C[t]["g2"]): hm[t] * C[t]["c"] for t in C}; A = sorted({a for a, _ in mu}); Gs = sorted({x for _, x in mu})
def lin(x, xs, ys):
    if x <= xs[0]: return ys[0] + (x - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
    if x >= xs[-1]: return ys[-1] + (x - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    return float(np.interp(x, xs, ys))
def est(a, x): return lin(x, Gs, [lin(a, A, [mu[(z, gg)] for z in A]) for gg in Gs])
t = [dict(tag=f"a{a:g}_g{x:g}_t0.1", ha=float(a), g2=x, hmu=est(a, x)) for a in (8.0, 11.0, 12.5) for x in (0.05, 0.1, 0.3)]
json.dump(dict(cands=t, taus=[0.003, 0.1], note="supplementary tau2 = 0.1 s layer; hmu from the tau2 = 0.3 s pass-2 interpolation (one pass)"), open("out/grid_t01.json", "w"), indent=1)
print(t)
