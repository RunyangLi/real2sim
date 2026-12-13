"""Replay the recorded PokeFlex pokes of one take in Newton and compare the rod force with the measurement.

    python poke_real.py takes/FoamDice_T1.npz --cell 0.005 --E 37000 --nu 0.1 --mass 0.140 --pokes 1,2 --out out/dice_c5

The take file comes from export_take.py: F (N,6) force/torque on the tool in the world frame, WT (N,4,4) tool pose
(origin = stick tip, metres), hull (convex hull points of the rest mesh, mm), ext (per-frame mesh min/max/mean, mm).
World/mesh frame: millimetres, +Y up. Simulation frame: metres, +Z up, floor at z = 0:  (x, y, z)_sim = (z, x, y - y_floor)_world.
"""
import argparse, os, sys, time
import numpy as np
from scipy.spatial import Delaunay
import poke_sim as PS

P = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])      # world (Y up) -> sim (Z up), right-handed


def load_take(path):
    D = np.load(path)
    y_floor = float(D["ext"][0, 1]) * 1e-3
    tip = D["WT"][:, :3, 3].astype(float) @ P.T; tip[:, 2] -= y_floor
    hull = D["hull"].astype(float) * 1e-3 @ P.T; hull[:, 2] -= y_floor
    Fw = D["F"][:, :3].astype(float) @ P.T                                # force on the tool, sim frame
    top = D["ext"][:, 4].astype(float) * 1e-3 - y_floor                    # per-frame highest mesh point
    return dict(tip=tip, hull=hull, F=Fw, top=top, axis=D["WT"][:, :3, 2].astype(float) @ P.T)


def split_pokes(tip, z_top, margin=0.012, pre=3, post=2):
    """Frame ranges of the pokes: runs of frames with the tip below z_top + margin, padded by a few frames."""
    inside = tip[:, 2] < z_top + margin
    runs, i = [], 0
    while i < len(inside):
        if inside[i]:
            j = i
            while j + 1 < len(inside) and inside[j + 1]:
                j += 1
            runs.append((max(i - pre, 0), min(j + post, len(inside) - 1))); i = j + 1
        else:
            i += 1
    return runs


def footprint(hull):
    """Yaw [rad] of the minimum-area rectangle around the footprint and its centre (x, y)."""
    best = None
    for th in np.deg2rad(np.arange(0.0, 90.0, 0.5)):
        c, s = np.cos(th), np.sin(th)
        u = hull[:, 0] * c + hull[:, 1] * s; v = -hull[:, 0] * s + hull[:, 1] * c
        area = (u.max() - u.min()) * (v.max() - v.min())
        if best is None or area < best[0]:
            uc, vc = 0.5 * (u.min() + u.max()), 0.5 * (v.min() + v.max())
            best = (area, th, np.array([uc * c - vc * s, uc * s + vc * c]))
    return best[1], best[2]


def place_model(glb, ref_hull):
    """Convex hull of a model file (Y up, metres) put on the floor at the footprint centre and yaw of the reference hull."""
    import trimesh
    from scipy.spatial import ConvexHull
    Vg = np.asarray(trimesh.load(glb, force="mesh").vertices, float) @ P.T
    Vg = Vg[ConvexHull(Vg).vertices]; Vg[:, 2] -= Vg[:, 2].min()
    th_m, c_m = footprint(Vg); th_r, c_r = footprint(ref_hull)
    d = th_r - th_m; c, s = np.cos(d), np.sin(d)
    xy = (Vg[:, :2] - c_m) @ np.array([[c, s], [-s, c]]) + c_r
    return np.c_[xy, Vg[:, 2]]


def box_mesh_from_hull(hull, cell):
    """Tet mesh of a convex body: grid aligned with the footprint's minimum-area rectangle, cells kept if their centre is inside the hull."""
    best = None
    for th in np.deg2rad(np.arange(0.0, 90.0, 0.5)):
        c, s = np.cos(th), np.sin(th)
        u = hull[:, 0] * c + hull[:, 1] * s; v = -hull[:, 0] * s + hull[:, 1] * c
        area = (u.max() - u.min()) * (v.max() - v.min())
        if best is None or area < best[0]:
            best = (area, th, u.min(), u.max(), v.min(), v.max())
    _, th, u0, u1, v0, v1 = best
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])            # sim -> box frame
    ext = np.array([u1 - u0, v1 - v0, hull[:, 2].max()])
    n = np.maximum(np.round(ext / cell).astype(int), 1); cs = ext / n
    tri = Delaunay(hull @ R.T)
    zc, yc, xc = np.meshgrid((np.arange(n[2]) + 0.5) * cs[2], v0 + (np.arange(n[1]) + 0.5) * cs[1], u0 + (np.arange(n[0]) + 0.5) * cs[0], indexing="ij")
    keep = tri.find_simplex(np.stack([xc.ravel(), yc.ravel(), zc.ravel()], 1)).reshape(zc.shape) >= 0
    Vb, T = PS.grid_tets(n[0], n[1], n[2], cs, origin=(u0, v0, 0.0), keep=keep)
    return Vb @ R, T, dict(yaw_deg=float(np.rad2deg(th)), ext=ext, n=n, cell=cs, kept=float(keep.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("take"); ap.add_argument("--cell", type=float, default=0.008)
    ap.add_argument("--E", type=float, default=37000.0); ap.add_argument("--nu", type=float, default=0.1)
    ap.add_argument("--mass", type=float, default=0.140); ap.add_argument("--pokes", default="1")
    ap.add_argument("--rod", default="cylinder"); ap.add_argument("--radius", type=float, default=0.010)
    ap.add_argument("--substeps", type=int, default=20); ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--friction", type=float, default=0.5); ap.add_argument("--k_damp", type=float, default=0.0); ap.add_argument("--tip_offset", type=float, default=0.0)
    ap.add_argument("--max_depth", type=float, default=1.0, help="stop each poke when the tip is this far below the rest top [m]")
    ap.add_argument("--model_glb", default=None); ap.add_argument("--geo_scale", type=float, default=1.0)
    ap.add_argument("--device", default=None); ap.add_argument("--out", default=None); ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    import warp as wp
    dev = a.device or ("cuda:0" if wp.is_cuda_available() else "cpu")
    tk = load_take(a.take)
    hull = place_model(a.model_glb, tk["hull"]) if a.model_glb else tk["hull"]
    if a.geo_scale != 1.0:                                              # uniform scale about the footprint centre on the floor
        c0 = np.r_[footprint(hull)[1], 0.0]; hull = (hull - c0) * a.geo_scale + c0
    V, T, info = box_mesh_from_hull(hull, a.cell)
    vol = PS.TetElastic(V, T).vol.sum(); rho = a.mass / vol
    z_top = V[:, 2].max(); fixed = V[:, 2] < 1e-6
    print(f"mesh: {len(V)} nodes, {len(T)} tets, cell {np.round(1e3*info['cell'],2)} mm, yaw {info['yaw_deg']:.1f} deg, box {np.round(1e3*info['ext'],1)} mm, kept {100*info['kept']:.1f} % of cells, volume {1e3*vol:.3f} L, density {rho:.1f} kg/m3")
    print(f"device {dev}; E {a.E:.0f} Pa, nu {a.nu}, rod {a.rod} r {1e3*a.radius:.0f} mm, substeps {a.substeps}, iters {a.iters}; rod axis in sim frame (mean) {tk['axis'].mean(0).round(3)}")
    runs = split_pokes(tk["tip"], z_top)
    print("pokes (frame ranges, 1-based):", [(i0 + 1, i1 + 1) for i0, i1 in runs])
    out = {}
    for pi in [int(s) for s in a.pokes.split(",")]:
        i0, i1 = runs[pi - 1]
        tip = tk["tip"][i0 : i1 + 1].copy(); tip[:, 2] -= a.tip_offset
        depth = z_top - tip[:, 2]
        if a.max_depth < 1.0:                                           # keep the loading branch up to max_depth
            stop = int(np.argmax(depth > a.max_depth)) if (depth > a.max_depth).any() else len(depth)
            tip, depth = tip[:stop], depth[:stop]
        base = tk["F"][max(i0 - 4, 0) : i0 + 2].mean(0)                  # force offset before contact
        Fm = tk["F"][i0 : i0 + len(tip)] - base
        t0 = time.time()
        r = PS.simulate_poke(V, T, a.E, a.nu, tip, a.radius, fixed, density=rho, substeps=a.substeps, iters=a.iters, settle_frames=3,
                             friction=a.friction, k_damp=a.k_damp, device=dev, rod_shape=a.rod, keep=np.where(V[:, 2] > z_top - 1e-6)[0], verbose=False)
        Fs = r["force"]                                                  # read at the nodes around the rod
        Fall = r["force_all"] - r["force_all"][0]                        # all free nodes, minus the unsettled-gravity offset
        m = depth > 0.002
        s = float(Fs[m, 2] @ Fm[m, 2] / (Fs[m, 2] @ Fs[m, 2])) if m.any() and abs(Fs[m, 2]).sum() > 0 else float("nan")
        print(f"poke {pi}: frames {i0+1}-{i0+len(tip)}, {time.time()-t0:.0f} s, max residual {r['residual'].max():.2e} N, min J {r['minJ'].min():.2f}, force scale to match (vertical) {s:.3f} -> E {s*a.E:.0f} Pa")
        if not a.quiet:
            print("fr depth_mm | meas Fz  sim Fz  (all) | meas Fx,Fy  sim Fx,Fy | contacts residual minJ top_sim top_meas")
            for k in range(len(tip)):
                print(f"{i0+k+1:3d} {1e3*depth[k]:7.1f} | {Fm[k,2]:7.2f} {Fs[k,2]:7.2f} {Fall[k,2]:7.2f} | {Fm[k,0]:6.2f} {Fm[k,1]:6.2f}  {Fs[k,0]:6.2f} {Fs[k,1]:6.2f} | {r['n_contact'][k]:3d} {r['residual'][k]:.1e} {r['minJ'][k]:5.2f} {1e3*r['x'][k][:,2].max():6.1f} {1e3*tk['top'][i0+k]:6.1f}")
        out[f"p{pi}_depth"] = depth; out[f"p{pi}_Fm"] = Fm; out[f"p{pi}_Fs"] = Fs; out[f"p{pi}_Fall"] = Fall; out[f"p{pi}_res"] = r["residual"]
        out[f"p{pi}_tipz"] = tip[:, 2]; out["z_top"] = z_top; out[f"p{pi}_frames"] = np.arange(i0 + 1, i0 + len(tip) + 1); out[f"p{pi}_scale"] = s; out[f"p{pi}_top_sim"] = r["x"][:, :, 2].max(1); out[f"p{pi}_top_meas"] = tk["top"][i0 : i0 + len(tip)]
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        np.savez_compressed(a.out + ".npz", E=a.E, nu=a.nu, cell=a.cell, **out)
        print("saved", a.out + ".npz")


if __name__ == "__main__":
    main()
