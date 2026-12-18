"""diagnose the element inversions of soft materials at the first table impact (0.25 m drop of the foam dice, group d0).
usage: python t_inv.py VARIANT   (base | s320 | i100)"""
import sys, json, time, numpy as np
import sim_group as SG
from common import ROOT, log_pid
var = sys.argv[1]; log_pid(f"t_inv {var}")
if var == "s320":
    SG.SIM["drop"]["S_high"] = 320
if var == "i100":
    SG.SIM["drop"]["I"] = 100
P = json.load(open(f"{ROOT}/plan.json"))
g = [x for x in P["groups"] if x["id"] == "train/B_foam_dice/d0"][0]
mats = [m for m in g["materials"] if m["slot"] in (5, 8, 0)]
orig = SG.check_world


def dihedral_min(P):
    fa = [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)]
    n = [np.cross(P[:, b] - P[:, a], P[:, c] - P[:, a]) for a, b, c in fa]
    n = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in n]
    ang = [np.degrees(np.pi - np.arccos(np.clip((n[i] * n[j]).sum(1), -1, 1))) for i in range(4) for j in range(i + 1, 4)]
    return np.min(ang, 0)


def cw(X, V0, T, *a, **k):
    ok, why = orig(X, V0, T, *a, **k)
    def vol(Y):
        return np.einsum("...ij,...ij->...i", np.cross(Y[..., T[:, 1], :] - Y[..., T[:, 0], :], Y[..., T[:, 2], :] - Y[..., T[:, 0], :]), Y[..., T[:, 3], :] - Y[..., T[:, 0], :])
    r = vol(X) / vol(V0)[None]
    ninv = (r <= 0).sum(1); bad = np.where((r <= 0).any(0))[0]
    zmin = X[..., 2].min(1); hit = int(np.argmax(zmin < 0.002))
    dq = dihedral_min(V0[T]); 
    print(f"  ok={ok} {why} | first table contact frame {hit} | min J {r.min():.3f} at frame {int(r.min(1).argmin())} | frames with inversion {int((ninv>0).sum())}"
          f" max#inv {int(ninv.max())} last-frame #inv {int(ninv[-1])} | min J last frame {r[-1].min():.3f}", flush=True)
    if len(bad):
        zb = X[r.min(1).argmin()][T[bad]].mean(1)[:, 2]
        print(f"    inverted tets {len(bad)}: rest min-dihedral {np.round(dq[bad], 1).tolist()[:12]} (mesh 1%-quantile {np.percentile(dq, 1):.1f}, min {dq.min():.1f}) | height at worst frame {np.round(zb*1000, 1).tolist()[:12]} mm", flush=True)
    return ok, why


SG.check_world = cw
t0 = time.time()
res = SG.run_group(g, mats, f"{ROOT}/smoke/inv_{var}", retry_seed=0)
print("RESULT", var, "failed", res["failed"], f"{time.time() - t0:.0f}s", flush=True)
