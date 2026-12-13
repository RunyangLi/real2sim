"""Compact JSON of the 1B curves for the report figures (rounded)."""
import os, json, numpy as np
OUT = os.path.expanduser("~/r2s_pokeflex/stage1/out"); Z = np.load(f"{OUT}/an1b.npz"); A = json.load(open(f"{OUT}/an1b.json"))
r = lambda a, n=1: [round(float(x), n) if np.isfinite(x) else None for x in np.ravel(a)]
o = {"edges": r(Z["edges"] * 1e3, 0)}
for t in ("T1p3", "T3p5"):
    if f"{t}_dep" not in Z.files:
        continue
    d = {"dep": r(Z[f"{t}_dep"]), "prof_data": r(Z[f"{t}_prof_data"][:, 0] * 1e3)}
    for nm in ("D0", "Dhat", "D2f"):
        d["Fm_" + nm] = r(Z[f"{t}_Fmeas_{nm}"])
    for c in A["cases"]:
        if not c.startswith(t):
            continue
        k = c[len(t) + 1:]
        d[k] = {"F": r(Z[f"{c}_F"]), "inv": r(Z[f"{c}_invvol"], 2), "jmin": r(Z[f"{c}_jminfr"], 3), "Fend_nz": r(Z[f"{c}_Fend_nz"]), "Fend_tz": r(Z[f"{c}_Fend_tz"]),
                "Fside_mag": r(Z[f"{c}_Fside_mag"]), "Fend_mag": r(Z[f"{c}_Fend_mag"]), "prof": r(Z[f"{c}_prof"][:, 0] * 1e3), "tilt": r(Z[f"{c}_tilt"], 0),
                "f0": A["cases"][c]["frames"]}
    o[t] = d
print(json.dumps(o, separators=(",", ":")))
