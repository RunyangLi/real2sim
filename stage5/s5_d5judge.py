"""Stage 5, 5D.1 judgement and the D1 landing point (CPU). Products: ~/r2s_pokeflex/stage5/out
    python s5_d5judge.py land        body-frame lowest point of the g40_cap8 D1 run at first contact -> out/d51_land.json (for the local mesh)
    python s5_d5judge.py judge       |dv_z| <= 0.03 m/s, |d|v_h|| <= 0.03 m/s, |d|w|| <= 3 % of every check against the baseline (cap 8, g5 9 mm),
                                     for g1 0.40 and 0.20 -> out/d51_judge.json (setting for the later drops: the baseline if all pass, else the
                                     setting that passes)
"""
import os, sys, json, numpy as np
OUT = os.path.expanduser("~/r2s_pokeflex/stage5/out"); MODE = sys.argv[1]


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


if MODE == "land":
    C = json.load(open(f"{OUT}/an5_contact_d51a.json")); fc = C["runs"]["d51a_g40_cap8"]["first"]
    jdump(dict(body_mm=fc["body_mm"], frame=fc["frame"], t_ms=fc["t_ms"]), f"{OUT}/d51_land.json"); print(" ".join("%.1f" % v for v in fc["body_mm"]))

elif MODE == "judge":
    rows = {}
    for nm in ("d51a", "d51b"):
        fn = f"{OUT}/an5_drop_{nm}.json"
        if os.path.exists(fn):
            for o in json.load(open(fn))["cases"]:
                rows[o["case"]["name"]] = o
    res = dict(tol=dict(vz=0.03, vh=0.03, w_rel=0.03), checks=[])
    for g in (40, 20):
        b = rows.get(f"g{g}_cap8")
        for nm, o in rows.items():
            if not nm.startswith(f"g{g}_") or nm == f"g{g}_cap8" or b is None:
                continue
            d = dict(vz=o["vz_b"] - b["vz_b"], vh=o["vh_b"] - b["vh_b"], w_rel=o["wb_abs"] / b["wb_abs"] - 1.0)
            ok = dict(vz=abs(d["vz"]) <= 0.03, vh=abs(d["vh"]) <= 0.03, w_rel=abs(d["w_rel"]) <= 0.03)
            res["checks"].append(dict(g1=g / 100, variant=nm, base=dict(vz=b["vz_b"], vh=b["vh_b"], w=b["wb_abs"]), var=dict(vz=o["vz_b"], vh=o["vh_b"], w=o["wb_abs"]),
                                      diff=d, ok=ok, pass_=bool(all(ok.values()))))
            print(nm, {k: round(v, 4) for k, v in d.items()}, ok, flush=True)
    capf = [c for c in res["checks"] if "cap1000" in c["variant"]]; meshf = [c for c in res["checks"] if "cap1000" not in c["variant"]]
    res["cap_ok"] = bool(all(c["pass_"] for c in capf)) if capf else None; res["mesh_ok"] = bool(all(c["pass_"] for c in meshf)) if meshf else None
    res["setting"] = dict(sub_cap=8 if res["cap_ok"] in (True, None) else 1000, local_mesh=bool(res["mesh_ok"] is False))
    jdump(res, f"{OUT}/d51_judge.json"); print("setting", res["setting"], "cap_ok", res["cap_ok"], "mesh_ok", res["mesh_ok"])
