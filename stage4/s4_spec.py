"""Stage 4B/4C candidate specs (pre-registered grids). Usage: s4_spec.py b0 | b1 | b2 | b3 | sr CV | c1 CV | c1t CV | ens CV
Writes out/spec_<step>.json: {"cands": [...]} in the s4_runs candidate format
(law 0: hmu = mu0, ha = alpha; law 1: hmu = sigma_p, ha = eps_p, eta, dd, rt = E_t / E0, hh = H, hs = s; g1, g2 Prony amplitudes)."""
import json, os, sys
import numpy as np

OUT = os.path.expanduser("~/r2s_pokeflex/stage4/out")
MU_S3 = 25570.70 / 0.6                    # stage 3 best mu0 (Pa)
P05 = 2.0 * MU_S3 / 12.5 * (2.0 - 0.5 ** 11.5)   # stage 3 best instantaneous uniaxial stress at strain 0.5 (Pa): hyperfoam w'(0.5) = 13.64 kPa
step = sys.argv[1]


def L(f):
    return json.load(open(f"{OUT}/{f}"))


def dump(name, cands, **kw):
    for c in cands:
        c.pop("c_pass1", None)
    json.dump(dict(cands=cands, step=step, **kw), open(f"{OUT}/spec_{name}.json", "w"), indent=1)
    print(name, [(c["tag"], round(c["hmu"], 1)) for c in cands])


def scaled(S, t):
    cd = dict(S["cands"][t]["cand"]); cd["hmu"] = cd["hmu"] * S["cands"][t]["c"]; return cd


c0 = L("spec_bg42.json")["cands"][0]["c_pass1"]                     # g4 baseline pass-1 scale of the stage 3 best
if step == "b0":
    dump("b0", [dict(tag=f"a{a}g{g2:g}", law=0, hmu=MU_S3 * c0, ha=float(a), g1=0.4, g2=g2) for a in (15, 18) for g2 in (0.0, 0.05, 0.10)], c0=c0)
elif step == "b1":
    sp0 = P05 * c0; cands = []
    for ep in (0.04, 0.08):
        for eta in (0.3, 1.0):
            for d in (0.3, 1.0):
                s = sp0 / ((1.0 - np.exp(-0.5 / ep)) + 0.5 * eta + 0.5 * d)
                cands.append(dict(tag=f"e{ep:g}h{eta:g}d{d:g}", law=1, hmu=float(s), ha=ep, eta=eta, dd=d, rt=1.0, hh=1.0, hs=1.0, g1=0.4, g2=0.05))
    dump("b1", cands, c0=c0, sp0=sp0)
elif step == "b2":
    S = L("an4_screen_b12_bg42_b02.json"); best = min([t for t in S["cands"] if t.startswith("e")], key=lambda t: S["cands"][t]["J"]); cd = scaled(S, best)
    dump("b2", [dict(cd, tag=f"H{H:g}s{s:g}g{g2:g}", hh=H, hs=s, g2=g2) for H in (0.4, 0.6, 0.8) for s in (1.0, 4.0) for g2 in (0.0, 0.05)], b1best=best)
elif step == "b3":
    S1 = L("an4_screen_b12_bg42_b02.json"); S2 = L("an4_screen_b22_bg42_b12.json")
    t1 = sorted([t for t in S1["cands"] if t.startswith("e")], key=lambda t: S1["cands"][t]["J"])[:2]
    t2 = sorted([t for t in S2["cands"] if t.startswith("H")], key=lambda t: S2["cands"][t]["J"])[:3]
    S0 = L("an4_screen_b02_bg42.json"); t0 = min([t for t in S0["cands"] if t.startswith("a")], key=lambda t: S0["cands"][t]["J"])
    dump("b3", [scaled(S1, t) for t in t1] + [scaled(S2, t) for t in t2], b0=t0, b1=t1, b2=t2, refs=["s3best", t0])
elif step == "sr":
    S = L(sys.argv[2]); b = S["best_all"]; cd = scaled(S, b)
    if int(cd.get("law", 0)) != 1:
        print("best is law 0: r_t does not apply"); sys.exit(0)
    dump("sr", [dict(cd, tag=f"rt{r:g}", rt=r) for r in (0.3, 3.0)], best=b)
elif step in ("c1", "c1t", "ens"):                                                              # 4C: material of the 4B best, quasi-static scale sigma (1 - g1) fixed
    S = L(sys.argv[2]); b = S["best_all"]; cd = scaled(S, b); cd.pop("tag", None); seq = cd["hmu"] * (1.0 - cd["g1"])
    if step == "c1":
        cases = [dict(cd, hmu=seq / (1.0 - g1), g1=g1, mu_f=0.6, drop=d, name=f"g{g1:g}_D{d}") for g1 in (0.20, 0.30, 0.36, 0.40, 0.44, 0.48) for d in (1, 2, 3)]
        json.dump(dict(cases=cases, best4b=b, sigma_eq=seq), open(f"{OUT}/dspec_c1.json", "w"), indent=1); print("c1", len(cases), "cases, sigma_eq %.1f" % seq)
    else:
        B = L("an4_g1_c1.json")["best"]; g1 = B["g1"] if all(B["ok"].values()) else cd["g1"]          # fast branch not fixed -> keep the 4B g1 (pre-registered)
        if step == "c1t":
            dump("c1t", [dict(cd, tag=f"g1_{g1:g}", hmu=seq / (1.0 - g1), g1=g1)], g1=g1, best4b=b)
        else:
            G4 = L("geo4a3.json"); Lm = np.asarray(G4["L_mm"], float); r0 = float(G4["r_mm"]); rng = np.random.default_rng(4); cases = []
            geo = [(Lm + rng.uniform(-0.4, 0.4, 3), r0 + rng.uniform(-1.3, 1.3)) for k in range(16)]
            for d in (1, 2, 3):
                for k, (Lk, rk) in enumerate(geo):
                    ax = rng.normal(size=3); ax /= np.linalg.norm(ax); ang = np.radians(rng.uniform(-2.0, 2.0)); mu = float(rng.uniform(0.4, 0.8))
                    cases.append(dict(cd, hmu=seq / (1.0 - g1), g1=g1, mu_f=mu, drop=d, name=f"D{d}_m{k:02d}", mesh=f"ens{k:02d}", h=(0.5e-3 * Lk).tolist(), r=1e-3 * rk,
                                      rotvec=(ang * ax).tolist()))
            json.dump(dict(cases=cases, best4b=b, g1=g1, sigma_eq=seq), open(f"{OUT}/dspec_ens.json", "w"), indent=1); print("ens", len(cases), "cases, g1", g1)
