"""vbd0 G0 diagnosis: why agent0's support-gap metric read ~28 mm once the far-field points (G2) were included. Reads agent0 outputs only.
Rebuilds the frame list of agent0's fixed flow (scenario A), fits the per-frame poses on agent0's final shape the way its report did, and lists the gap per frame."""
import os, sys, json, numpy as np
from v_common import *
import g_obs as O
sys.path.insert(0, HOME + "/agent0"); import a0_geom as G                                  # read-only import of the agent0 geometry tools (no file is written by this module)
pidlog(os.getpid(), "g_diag"); scn = O.load_scene("A", "L1"); pub = scn["pub"]; V = np.load(HOME + "/agent0/out/A_L1_fixed/shape_final.npy"); tri = scn["tri"]; surf = G.Surf(V, tri); zf = pub["z_floor"]; rows = []
for n in pub["takes_fit"]:
    tk = scn["takes"][n]; sp = pub["start_pose"][str(n)]; R0, t0 = np.array(sp["R"]), np.array(sp["t"])
    for k in range(tk["nf"]):
        free = bool(tk["free"][k]); P = tk["pts"][k]
        if not free:
            P = P[np.linalg.norm(P - tk["tips"][k], axis=1) > 0.080]
        for sup in (True, False):
            R, t, d = G.fit_pose(surf, P, R0, t0, SIG_S, zf if sup else None, 0.00003, iters=8); Xw = V[surf.sv] @ R.T + t; rows.append(dict(take=n, k=k, free=free, support=sup, npts=len(P), gap_mm=1e3 * float(Xw[:, 2].min() - zf), rms_mm=1e3 * float(np.sqrt((d ** 2).mean())),
                ang_deg=float(np.degrees(np.arccos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1)))), shift_mm=1e3 * float(np.linalg.norm(t - t0)), Fz=float(tk["F"][k, 2]), zmin_pts_mm=1e3 * float(P[:, 2].min()) if len(P) else None))
jdump(rows, A0 + "/out/g_diag.json")
for sup in (True, False):
    for fr in (True, False):
        r = [x for x in rows if x["support"] == sup and x["free"] == fr]; g = np.array([abs(x["gap_mm"]) for x in r]); w = r[int(g.argmax())]
        print(f"support row {sup} | {'free' if fr else 'deformed (far points)'} frames {len(r)}: |gap| median {np.median(g):.3f} p90 {np.percentile(g, 90):.3f} max {g.max():.3f} mm; worst: take {w['take']} frame {w['k']} npts {w['npts']} gap {w['gap_mm']:.2f} rms {w['rms_mm']:.2f} angle {w['ang_deg']:.1f} deg shift {w['shift_mm']:.1f} mm Fz {w['Fz']:.1f}")
r = sorted([x for x in rows if x["support"] and not x["free"]], key=lambda x: -abs(x["gap_mm"]))[:8]
for x in r: print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in x.items()})
print("few-point frames:", sorted(set((x["take"], x["k"], x["npts"]) for x in rows if x["npts"] < 300))[:12])
