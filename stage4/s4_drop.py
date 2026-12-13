"""Stage 4C drop analysis (CPU). Products in ~/r2s_pokeflex/stage4/out.
    python s4_drop.py drops NAME     post-bounce state of every out/dr_NAME_*.npz (stage 3 accounting code, geometry from the run file) -> an4_drop_NAME.json
    python s4_drop.py g1 NAME        4C: table over g1 of the drop objective on (v_z, |v_h|) only, leave-one-drop-out -> an4_g1_NAME.json
    python s4_drop.py ens NAME       4C: 5-95 % bands of |w|, v_z, |v_h| over the ensemble members of each drop -> an4_ens_NAME.json
The accounting functions (flight fits before and after the bounce, spin fits, contact hooks, data block) are taken unchanged from
stage3/s3_an.py (block 'if MODE in ("drops", "dcv")') and executed here; nothing in stage 3 is modified.
"""
import os, sys, json, textwrap, numpy as np
HOME = os.path.expanduser("~/r2s_pokeflex"); S3 = HOME + "/stage3"; S2 = HOME + "/stage2"; PH = HOME + "/phys"; OUT = HOME + "/stage4/out"
sys.path[:0] = [S3, S2, PH]
MODE, NAME = sys.argv[1], sys.argv[2]


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


src = open(f"{S3}/s3_an.py").read(); a = src.index('if MODE in ("drops", "dcv"):'); b = src.index('if MODE == "drops":')
G = dict(__name__="s3_drop_block", os=os, sys=sys, json=json, np=np, PH=PH, OUT=OUT, jdump=jdump, M9=np.load(f"{PH}/takes/dice_mesh_u9.npz"))
exec(compile(textwrap.dedent(src[a:b].split("\n", 1)[1]), "s3_an.py[drops block]", "exec"), G)
drop_case, data_block = G["drop_case"], G["data_block"]
TOLZ, TOLH = 0.10, 0.20

if MODE == "drops":
    res = dict(tag=NAME, data={f"D{i + 1}": data_block(i) for i in range(3)}, cases=[])
    for fn in sorted(f for f in os.listdir(OUT) if f.startswith(f"dr_{NAME}_") and f.endswith(".npz")):
        o = drop_case(f"{OUT}/{fn}"); o["file"] = fn; res["cases"].append(o); c = o["case"]; d = res["data"][f"D{c['drop']}"]
        print(fn[3:-4], "|w| %.2f (%.2f) vz %.3f (%.3f) vh %.3f (%.3f) v_b %s (%s) jmin %.3f" % (o["wb_abs"], d["wb_abs"], o["vz_b"], d["vz_b"], o["vh_b"], d["vh_b"],
              np.round(o["v_b"], 3).tolist(), np.round(d["v_b"], 3).tolist(), o["jmin"]), flush=True)
    jdump(res, f"{OUT}/an4_drop_{NAME}.json")

elif MODE == "g1":
    A = json.load(open(f"{OUT}/an4_drop_{NAME}.json")); drops = sorted({o["case"]["drop"] for o in A["cases"]})

    def Jd(o):
        e = o["err"]; return (e["vz"] / TOLZ) ** 2 + (e["vh"] / TOLH) ** 2
    keys = sorted({o["case"]["g1"] for o in A["cases"]}); res = dict(tag=NAME, drops=drops, table=[], loo=[])
    for k in keys:
        tab = {o["case"]["drop"]: o for o in A["cases"] if o["case"]["g1"] == k}
        row = dict(g1=k, J={d: Jd(o) for d, o in tab.items()}, err={d: o["err"] for d, o in tab.items()}, vz={d: o["vz_b"] for d, o in tab.items()},
                   vh={d: o["vh_b"] for d, o in tab.items()}, wb={d: o["wb_abs"] for d, o in tab.items()}, v_b={d: o["v_b"] for d, o in tab.items()},
                   hooks={d: o["hooks"] for d, o in tab.items()}, jmin={d: o["jmin"] for d, o in tab.items()})
        row["J_mean"] = float(np.mean(list(row["J"].values()))); res["table"].append(row)
        print("g1 %.2f J %.2f" % (k, row["J_mean"]), {d: (round(e["vz"], 3), round(e["vh"], 3), round(e["w_rel"], 3)) for d, e in row["err"].items()}, flush=True)
    for h in drops:
        tr = [d for d in drops if d != h]; bst = min(res["table"], key=lambda r: np.mean([r["J"][d] for d in tr]))
        e = bst["err"][h]; ok = dict(vz=bool(abs(e["vz"]) <= TOLZ), vh=bool(abs(e["vh"]) <= TOLH))
        res["loo"].append(dict(held_out=h, g1=bst["g1"], err=e, ok=ok, pass_=bool(all(ok.values())))); print("LOO D%d -> g1 %.2f" % (h, bst["g1"]), e, ok, flush=True)
    best = min(res["table"], key=lambda r: r["J_mean"]); res["best"] = dict(g1=best["g1"], err=best["err"])
    res["best"]["ok"] = {d: bool(abs(best["err"][d]["vz"]) <= TOLZ and abs(best["err"][d]["vh"]) <= TOLH) for d in drops}
    res["loo_g1"] = sorted({f["g1"] for f in res["loo"]}); print("best", res["best"]["g1"], res["best"]["ok"], "| LOO g1", res["loo_g1"]); jdump(res, f"{OUT}/an4_g1_{NAME}.json")

elif MODE == "ens":
    A = json.load(open(f"{OUT}/an4_drop_{NAME}.json")); res = dict(tag=NAME, drops={})
    for d in sorted({o["case"]["drop"] for o in A["cases"]}):
        C = [o for o in A["cases"] if o["case"]["drop"] == d]; D = A["data"][f"D{d}"]; band = {}
        for k in ("wb_abs", "vz_b", "vh_b"):
            v = np.array([o[k] for o in C]); q = np.percentile(v, [5, 50, 95]); band[k] = dict(q05=q[0], q50=q[1], q95=q[2], data=D[k], inside=bool(q[0] <= D[k] <= q[2]), values=v)
        res["drops"][d] = dict(n=len(C), **band); print("D%d n %d" % (d, len(C)), {k: (np.round([b["q05"], b["q50"], b["q95"]], 3).tolist(), round(b["data"], 3), b["inside"]) for k, b in band.items()}, flush=True)
    jdump(res, f"{OUT}/an4_ens_{NAME}.json")
