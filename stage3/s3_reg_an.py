"""T1 poke 3 regression (3D): final (g1, mu0) against g1 = 0.3 at the same mu_eq, 3A tolerances -> out/an_reg_final.json"""
import sys, glob, os
sys.argv = ["s3_an.py", "none"]
exec(open(os.path.expanduser("~/r2s_pokeflex/stage3/s3_an.py")).read())
fs = sorted(glob.glob(f"{OUT}/reg_final_*.npz")); print([os.path.basename(f) for f in fs])
o = {}
for fn in fs:
    t = os.path.basename(fn)[10:-4]; Z = np.load(fn); o[t] = short(A2.poke_metrics(fn, scale=True)); o[t]["cand"] = str(Z["cand"])
    print(t, o[t]["cand"], {k: round(float(v), 4) for k, v in o[t].items() if k != "cand"}, flush=True)
ref = [t for t in o if t.endswith("0.3")][0]; fin = [t for t in o if t != ref][0]
d = compare(o[fin], o[ref]); print(fin, "vs", ref, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
jdump(dict(ref=o[ref], final=o[fin], diff=d, tol=TOL), f"{OUT}/an_reg_final.json")
