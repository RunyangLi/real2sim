import json, sys, os, numpy as np
sys.argv = ["s5_an.py", "none"]; sys.path.insert(0, os.path.expanduser("~/r2s_pokeflex/stage5"))
os.chdir(os.path.expanduser("~/r2s_pokeflex/stage5"))
import s5_an as A
OUT = "out"
def load(nm):
    L = json.load(open(f"{OUT}/arch5_{nm}.json"))
    for o in L:
        for k in ("dep", "Fs0", "Fm", "prof_rings_mm"):
            if k in o: o[k] = np.asarray(o[k], float)
    return L
res = {}
for nm in ["a5L9", "a5L45", "a54bgL9", "a54bgL45", "a54rfL9", "a54rfL45", "b5L9", "b5L45", "a53L9", "a53L45"]:
    if not os.path.exists(f"{OUT}/arch5_{nm}.json"): print(nm, "missing"); continue
    rows = []
    for o in load(nm):
        if o["tag"] != "M1": continue
        if o.get("failed"): rows.append(dict(poke=o["poke"], failed=True, fail_frame=o["fail_frame"])); continue
        rows.append(A.rec_metrics(o)); rows[-1]["geo"] = o.get("geo")
    res[nm] = rows
    print(nm, " | ".join("p%d FAIL" % r["poke"] if r.get("failed") else "p%d pk%.1f sl%.2f rL%.2f rU%.2f sep%.1f d%.2f%s J%.2f inv%.1f t%.1f" % (r["poke"], r["peak"], r["slope"], r["rmsL"], r["rmsU"], r["sep"], r["dent"], "*" if r["dent_valid"] else "", r["jmin"], r["inv_ml"], r["tilt"]) for r in rows), flush=True)
def p3(nm):
    return next((r for r in res.get(nm, []) if r["poke"] == 3 and not r.get("failed")), None)
gap = {}
for lab, a, b in (("base", "a5L9", "a5L45"), ("bg", "a54bgL9", "a54bgL45"), ("rf", "a54rfL9", "a54rfL45")):
    ra, rb = p3(a), p3(b)
    if ra and rb:
        gap[lab] = dict(peak_pct=100 * abs(rb["peak"] - ra["peak"]) / rb["peak"], slope=abs(rb["slope"] - ra["slope"]), dent_mm=abs(rb["dent"] - ra["dent"]), rmsL=abs(rb["rmsL"] - ra["rmsL"]))
print("gap 9->4.5 poke 3:", {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in gap.items()})
json.dump(dict(rows=res, gap=gap), open(f"{OUT}/an5_a54_a53_b5.json", "w"), indent=1, default=float)
