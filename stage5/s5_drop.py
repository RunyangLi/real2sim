"""Stage 5 drop analysis (CPU). Products in ~/r2s_pokeflex/stage5/out.
    python s5_drop.py drops NAME     post-bounce state of every out/dr_NAME_*.npz -> an5_drop_NAME.json (stage 3 accounting code, as stage4/s4_drop.py)
    python s5_drop.py g1 NAME        table over g1 of the objective on v_z only (5D.3), leave-one-drop-out -> an5_g1_NAME.json
    python s5_drop.py ens NAME       5-95 % bands of |w|, v_z, |v_h| and the spin-axis direction over the members of each drop -> an5_ens_NAME.json
    python s5_drop.py contact NAME   first contact of every run (time after the start frame, body-frame and world location of the lowest point)
                                     and the same from the data poses of the drop -> an5_contact_NAME.json
The accounting functions are taken unchanged from stage3/s3_an.py (block 'if MODE in ("drops", "dcv")') and executed here. For a run on a
superelliptic geometry (run file P != 2) the two rounded-box helpers of that block are replaced by their p-norm forms: the lowest point
t_z - sum_k |R_2k| (h_k - r) - r ||R_2,:||_q and the support point, q = p / (p - 1) (the body is the inner box plus the p-norm ball of radius r).
Data poses (u9 geometry) keep p = 2. Nothing in stages 2-4 is modified.
"""
import os, sys, json, textwrap, numpy as np
HOME = os.path.expanduser("~/r2s_pokeflex"); S3 = HOME + "/stage3"; S2 = HOME + "/stage2"; PH = HOME + "/phys"; OUT = HOME + "/stage5/out"
sys.path[:0] = [S3, S2, PH]
MODE, NAME = sys.argv[1], sys.argv[2]


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


src = open(f"{S3}/s3_an.py").read(); a = src.index('if MODE in ("drops", "dcv"):'); b = src.index('if MODE == "drops":')
G = dict(__name__="s3_drop_block", os=os, sys=sys, json=json, np=np, PH=PH, OUT=OUT, jdump=jdump, M9=np.load(f"{PH}/takes/dice_mesh_u9.npz"))
exec(compile(textwrap.dedent(src[a:b].split("\n", 1)[1]), "s3_an.py[drops block]", "exec"), G)
drop_case, data_block, DD, dp = G["drop_case"], G["data_block"], G["DD"], G["dp"]
H9, RAD9 = G["H9"], G["RAD9"]; CUR_P = [2.0]; _low0 = DD.low_point; _sup0 = G["support"]
TOLZ = 0.10


def _is_u9(h, r):
    return np.allclose(np.asarray(h, float), H9) and abs(float(r) - RAD9) < 1e-12


def low_point_p(R, t, h, r):
    p = 2.0 if _is_u9(h, r) else CUR_P[0]
    if p == 2.0:
        return _low0(R, t, h, r)
    q = p / (p - 1.0); a = np.abs(R[..., 2, :]); return t[..., 2] - (a * (np.asarray(h) - r)).sum(-1) - r * (a ** q).sum(-1) ** (1.0 / q)


def support_p(R, t, H, RAD):
    p = 2.0 if _is_u9(H, RAD) else CUR_P[0]
    if p == 2.0:
        return _sup0(R, t, H, RAD)
    q = p / (p - 1.0); d = R.T @ np.array([0, 0, -1.0]); xs = RAD * np.sign(d) * np.abs(d) ** (q - 1) / (np.abs(d) ** q).sum() ** ((q - 1) / q)
    return R @ (np.sign(d) * (H - RAD) + xs) + t


DD.low_point = low_point_p; G["support"] = support_p


def case_p(fn):
    Z = np.load(fn); CUR_P[0] = float(Z["P"]) if "P" in Z.files else 2.0; return Z


def first_contact(R, t, H, RAD, zf, thr=0.0):
    low = DD.low_point(R, t, H, RAD) - zf; k = int(np.argmax(low <= thr)) if (low <= thr).any() else None
    if k is None:
        return None
    k0 = max(k - 1, 0); s = (low[k0] - thr) / max(low[k0] - low[k], 1e-12) if k > 0 else 0.0
    pw = support_p(R[k], t[k], H, RAD); pb = R[k].T @ (pw - t[k])
    return dict(frame=k, t_ms=1e3 * (k0 + s) / 60.0, world_xy_mm=(1e3 * pw[:2]).tolist(), body_mm=(1e3 * pb).tolist(), low_mm=(1e3 * low[max(k - 3, 0):k + 2]).tolist())


if MODE == "drops":
    res = dict(tag=NAME, data={f"D{i + 1}": data_block(i) for i in range(3)}, cases=[])
    for fn in sorted(f for f in os.listdir(OUT) if f.startswith(f"dr_{NAME}_") and f.endswith(".npz")):
        case_p(f"{OUT}/{fn}"); o = drop_case(f"{OUT}/{fn}"); o["file"] = fn; o["p"] = CUR_P[0]; res["cases"].append(o); c = o["case"]; d = res["data"][f"D{c['drop']}"]
        print(fn[3:-4], "|w| %.2f (%.2f) vz %.3f (%.3f) vh %.3f (%.3f) v_b %s (%s) jmin %.3f" % (o["wb_abs"], d["wb_abs"], o["vz_b"], d["vz_b"], o["vh_b"], d["vh_b"],
              np.round(o["v_b"], 3).tolist(), np.round(d["v_b"], 3).tolist(), o["jmin"]), flush=True)
    jdump(res, f"{OUT}/an5_drop_{NAME}.json")

elif MODE == "g1":
    A = json.load(open(f"{OUT}/an5_drop_{NAME}.json")); drops = sorted({o["case"]["drop"] for o in A["cases"]})
    keys = sorted({o["case"]["g1"] for o in A["cases"]}); res = dict(tag=NAME, drops=drops, table=[], loo=[], objective="(v_z error / 0.10)^2 per drop")
    for k in keys:
        tab = {o["case"]["drop"]: o for o in A["cases"] if o["case"]["g1"] == k}
        row = dict(g1=k, J={d: (o["err"]["vz"] / TOLZ) ** 2 for d, o in tab.items()}, err={d: o["err"] for d, o in tab.items()}, vz={d: o["vz_b"] for d, o in tab.items()},
                   vh={d: o["vh_b"] for d, o in tab.items()}, wb={d: o["wb_abs"] for d, o in tab.items()}, jmin={d: o["jmin"] for d, o in tab.items()})
        row["J_mean"] = float(np.mean(list(row["J"].values()))); res["table"].append(row)
        print("g1 %.2f J %.2f" % (k, row["J_mean"]), {d: (round(e["vz"], 3), round(e["vh"], 3), round(e["w_rel"], 3)) for d, e in row["err"].items()}, flush=True)
    for h in drops:
        tr = [d for d in drops if d != h]; bst = min(res["table"], key=lambda r: np.mean([r["J"][d] for d in tr])); e = bst["err"][h]
        res["loo"].append(dict(held_out=h, g1=bst["g1"], err=e, ok=bool(abs(e["vz"]) <= TOLZ))); print("LOO D%d -> g1 %.2f" % (h, bst["g1"]), e, flush=True)
    best = min(res["table"], key=lambda r: r["J_mean"]); res["best"] = dict(g1=best["g1"], err=best["err"], ok={d: bool(abs(best["err"][d]["vz"]) <= TOLZ) for d in drops})
    print("best", res["best"]["g1"], res["best"]["ok"], "| LOO g1", sorted({f["g1"] for f in res["loo"]})); jdump(res, f"{OUT}/an5_g1_{NAME}.json")

elif MODE == "ens":
    A = json.load(open(f"{OUT}/an5_drop_{NAME}.json")); res = dict(tag=NAME, drops={})
    for d in sorted({o["case"]["drop"] for o in A["cases"]}):
        C = [o for o in A["cases"] if o["case"]["drop"] == d]; D = A["data"][f"D{d}"]; band = {}
        for k in ("wb_abs", "vz_b", "vh_b"):
            v = np.array([o[k] for o in C]); q = np.percentile(v, [5, 50, 95]); band[k] = dict(q05=q[0], q50=q[1], q95=q[2], data=D[k], inside=bool(q[0] <= D[k] <= q[2]), values=v)
        ax = np.array([np.asarray(o["w_b"]) / max(np.linalg.norm(o["w_b"]), 1e-12) for o in C]); axd = np.asarray(D["w_b"], float) / np.linalg.norm(D["w_b"])
        mid = ax.mean(0); mid /= np.linalg.norm(mid); ang = np.degrees(np.arccos(np.clip(ax @ mid, -1, 1))); qa = np.percentile(ang, [5, 50, 95])
        a_d = float(np.degrees(np.arccos(np.clip(axd @ mid, -1, 1))))                                    # spin axis: data inside the 95 % cone around the members' mean axis
        band["spin_axis_deg"] = dict(q05=qa[0], q50=qa[1], q95=qa[2], data=a_d, inside=bool(a_d <= qa[2]), values=ang, mean_axis=mid)
        res["drops"][d] = dict(n=len(C), **band); print("D%d n %d" % (d, len(C)), {k: (np.round([b["q05"], b["q50"], b["q95"]], 3).tolist(), round(b.get("data", np.nan), 3), b["inside"]) for k, b in band.items()}, flush=True)
    jdump(res, f"{OUT}/an5_ens_{NAME}.json")

elif MODE == "contact":
    res = dict(tag=NAME, data={}, runs={})
    for i in range(3):
        st = dp.start[i]; Pz = dp.poses[i]; res["data"][f"D{i + 1}"] = first_contact(Pz["R"][st["j0"]:], Pz["t"][st["j0"]:], H9, RAD9, st["zf"])
    for fn in sorted(f for f in os.listdir(OUT) if f.startswith(f"dr_{NAME}_") and f.endswith(".npz")):
        Z = case_p(f"{OUT}/{fn}"); c = json.loads(str(Z["case"])); fc = first_contact(Z["R"], Z["c"], np.asarray(Z["H"], float), float(Z["RAD"]), float(Z["zf"]))
        res["runs"][fn[3:-4]] = dict(drop=c["drop"], p=CUR_P[0], first=fc); print(fn[3:-4], fc, "| data", res["data"][f"D{c['drop']}"], flush=True)
    jdump(res, f"{OUT}/an5_contact_{NAME}.json")
