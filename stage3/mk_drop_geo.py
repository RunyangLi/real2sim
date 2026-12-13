import json
cv = json.load(open("out/an_cv_c9b_r8.json")); b = cv["best_all"]; C = cv["cands"][b]
mu_eq = C["mu_eq_kPa"] * 1e3; ha = C["ha"]; g2 = C["g2"]; cases = []
for d in (1, 3):
    cases.append(dict(name=f"D{d}_u9", drop=d, mesh="u9", ha=ha, g1=0.3, g2=g2, mu_eq=mu_eq, mu_f=0.6))
    for L in (0.1553, 0.1567, 0.1580):
        for r in (0.030, 0.034, 0.038):
            cases.append(dict(name=f"D{d}_L{L * 1e3:.1f}_r{r * 1e3:.0f}", drop=d, L=L, r=r, ha=ha, g1=0.3, g2=g2, mu_eq=mu_eq, mu_f=0.6))
json.dump(dict(best=b, cases=cases), open("out/drop_geo.json", "w"), indent=1); print(b, ha, g2, mu_eq, len(cases))
