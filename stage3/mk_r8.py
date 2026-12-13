import json, numpy as np
cv = json.load(open("out/an_cv_c9b.json")); C = cv["cands"]; spec = json.load(open("out/grid_c9b.json")); hm = {c["tag"]: c["hmu"] for c in spec["cands"]}
mu = {(C[t]["ha"], C[t]["g2"]): hm[t] * C[t]["c"] for t in C}
A = sorted({a for a, _ in mu}); Gs = sorted({g for _, g in mu})
def lin(x, xs, ys):
    if x <= xs[0]: return ys[0] + (x - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
    if x >= xs[-1]: return ys[-1] + (x - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    return float(np.interp(x, xs, ys))
def est(a, g): return lin(g, Gs, [lin(a, A, [mu[(x, gg)] for x in A]) for gg in Gs])
b = cv["best_all"]; a0, g0 = C[b]["ha"], C[b]["g2"]
cands = [dict(tag=f"a{a:g}_g{round(g, 3):g}", ha=float(a), g2=round(float(g), 3), hmu=est(a, g)) for a in (a0 - 1.5, a0, a0 + 1.5) for g in (g0 - 0.05, g0, g0 + 0.05)
         if not (a == a0 and abs(g - g0) < 1e-9) and g > -1e-9]
json.dump(dict(cands=cands, center=b, note="refinement: alpha +-1.5, g2 +-0.05 around the pass-2 best; hmu interpolated linearly from the pass-2 coarse grid"), open("out/grid_r8.json", "w"), indent=1)
print(cands)
