"""T1 pokes: old poke model (VBD replay on the sharp box mesh, base friction + placement, relaxation applied to the force afterwards)
against the unified simulator (rounded mesh, explicit FEM, relaxation in the stress), both with the agent3 material.
Same metrics: vertical force error, surface distance and tracking error (outside 30 mm of the stick), dent gap near/far.

    python old_vs_new.py out/unified/s0_u9
"""
import sys, json, numpy as np
from scipy.spatial import cKDTree
import physid as PI
from poke_real import load_take

new = sys.argv[1]
sp = json.load(open("out/agent3/result.json"))["final_spec"]["sim"]
P = PI.Problem("takes/FoamDice_T1.npz", "takes/FoamDice_T1_frames.npz", "takes/FoamDice_T1_tracks.npz", out="out/agent3", workers=1)
fin = np.load("out/agent3/final.npz"); Fp_old, Fm = fin["agent_final_Fp"], fin["Fm"]
tk = load_take("takes/FoamDice_T1.npz"); pts = np.load("takes/FoamDice_T1_frames.npz")["pts"].astype(float)
S = json.load(open(new + "/summary.json"))["takes"]["1"]["pokes"]; D = np.load(new + "/take_T1.npz")
Xs, tri, surf, f0, Fn = D["Xs"].astype(float), D["tri"], D["surf"], int(D["f0"]), D["F"]
loc = -np.ones(int(surf.max()) + 1, int); loc[surf] = np.arange(len(surf)); tl = loc[tri]
edg = np.unique(np.sort(np.concatenate([tl[:, [0, 1]], tl[:, [1, 2]], tl[:, [0, 2]]]), 1), axis=0)
smp = lambda X: np.concatenate([X, X[tl].mean(1), 0.5 * (X[edg[:, 0]] + X[edg[:, 1]])])
rms = lambda x: float(np.sqrt(np.mean(np.asarray(x, float) ** 2)))


def gaps(Sd, kd):
    tip = tk["tip"][kd]; Pd = pts[kd]; ro = np.hypot(Pd[:, 0] - tip[0], Pd[:, 1] - tip[1]); rs = np.hypot(Sd[:, 0] - tip[0], Sd[:, 1] - tip[1]); g = {}
    for name, lo, hi in (("near", 0.015, 0.040), ("far", 0.050, 0.080)):
        mo = (ro >= lo) & (ro < hi) & (Pd[:, 2] > 0.06); ms = (rs >= lo) & (rs < hi)
        g[name] = 1e3 * (np.percentile(Pd[mo, 2], 90) - np.percentile(Sd[ms, 2], 99)) if mo.sum() > 3 and ms.sum() > 3 else float("nan")
    return g


rows = []
for p in range(1, len(P.runs) + 1):
    i0, i1 = P.runs[p - 1]; kd = i0 + int(np.argmin(tk["tip"][i0 : i1 + 1, 2]))
    so = P.shape(sp, p); go = so["gap"]
    gn = gaps(smp(Xs[kd - f0]), kd); n = [s for s in S if s["poke"] == p][0]
    Fo = Fp_old[i0 : i1 + 1, 2]; Fz = Fm[i0 : i1 + 1, 2]
    rows.append((p, 100 * (Fo.max() / Fz.max() - 1), n["peak_err_pct"], rms(Fo - Fz), n["rFz"], 1e3 * rms(so["d"]), n["rS"], 1e3 * rms(so["t"]), n["rT"],
                 go["near"], gn["near"], go["far"], gn["far"], so["minJ"], n["minJ"]))
print("poke | peak err % old/new | Fz rms N old/new | surface rms mm old/new | tracking rms mm old/new | dent gap near mm old/new | far old/new | minJ old/new")
for r in rows:
    print("%d | %+6.1f %+6.1f | %5.1f %5.1f | %5.1f %5.1f | %5.1f %5.1f | %5.1f %5.1f | %5.1f %5.1f | %5.2f %5.2f" % r)
json.dump(dict(rows=rows), open(new + "/old_vs_new.json", "w"), default=float)
