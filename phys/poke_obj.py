"""Replay the recorded pokes of a PokeFlex take on any model mesh in Newton, and compare force and contact onset.

    python poke_obj.py <take_dir> --model dataset            --mass 0.105 --E 43000 --nu 0.3 --out out/bunny_gt
    python poke_obj.py <take_dir> --model path/to/object.glb --mass 0.105 --E 43000 --nu 0.3 --out out/bunny_model

take_dir holds robot_data.json (per frame: forces [N, world], T_WT tool pose, origin = stick tip [m]) and meshes/*.obj
(per-frame dataset mesh, mm, +Y up). Simulation frame: metres, +Z up, floor z = 0, (x, y, z)_sim = (z, x, y - y_floor)_world.
A model file (.glb, +Y up, metres) keeps its own size; it is put on the floor and turned/shifted for the best overlap
with the rest-frame dataset mesh (pose only). The body is a voxel tet mesh of the filled model; its base nodes are pinned.
"""
import argparse, glob, json, os, time
import numpy as np
import trimesh
import poke_sim as PS

P = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])      # world (Y up) -> sim (Z up)


def read_obj(path):
    V, Fc = [], []
    for l in open(path):
        if l.startswith("v "):
            V.append(l.split()[1:4])
        elif l.startswith("f "):
            Fc.append([int(t.split("/")[0]) - 1 for t in l.split()[1:4]])
    return np.array(V, float), np.array(Fc, int)


def solid_points(mesh, pitch):
    return np.asarray(mesh.voxelized(pitch).fill().points)


def register(model, data, pitch=0.004):
    """Yaw about z and xy shift that best overlap the model with the dataset solid (model size unchanged). Returns the placed mesh."""
    B = solid_points(data, pitch); cB = B[:, :2].mean(0)
    Vm = np.asarray(model.vertices, float).copy(); Vm[:, 2] -= Vm[:, 2].min()
    A = solid_points(trimesh.Trimesh(Vm, model.faces, process=False), pitch); cA = A[:, :2].mean(0)
    iB = np.unique(np.round((B - [cB[0], cB[1], 0.0]) / pitch).astype(np.int64), axis=0)
    pad = 60; off = iB.min(0) - pad; shp = iB.max(0) - off + pad
    G = np.zeros(shp, bool); G[tuple((iB - off).T)] = True; nB = len(iB)
    rng = np.random.default_rng(0)
    Ad = np.vstack([A, np.repeat(A, 2, 0) + (rng.random((2 * len(A), 3)) - 0.5) * pitch]) - [cA[0], cA[1], 0.0]

    def place(Q, deg, t=(0.0, 0.0)):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        return np.column_stack([c * Q[:, 0] - s * Q[:, 1] + t[0], s * Q[:, 0] + c * Q[:, 1] + t[1], Q[:, 2]])

    def iou(Q):
        k = np.round(Q / pitch).astype(np.int64) - off
        ok = np.all((k >= 0) & (k < shp), 1); k = np.unique(k[ok], axis=0)
        inter = int(G[tuple(k.T)].sum()); n = len(np.unique(np.round(Q / pitch).astype(np.int64), axis=0))
        return inter / (n + nB - inter)

    v, a0 = max((iou(place(Ad, a)), a) for a in range(0, 360, 5))
    v, a0 = max((iou(place(Ad, a)), a) for a in np.arange(a0 - 4, a0 + 4.1, 1.0)); bt = (0.0, 0.0)
    for _ in range(2):
        c0 = bt
        for dx in (-0.008, -0.004, 0, 0.004, 0.008):
            for dy in (-0.008, -0.004, 0, 0.004, 0.008):
                t = (c0[0] + dx, c0[1] + dy); w = iou(place(Ad, a0, t))
                if w > v:
                    v, bt = w, t
    Vp = place(Vm - [cA[0], cA[1], 0.0], a0, bt) + [cB[0], cB[1], 0.0]
    return trimesh.Trimesh(Vp, model.faces, process=False), dict(iou=float(v), yaw=float(a0), shift=bt)


def voxel_tets(mesh, cell):
    """Tet mesh of the filled solid. Occupancy is taken at half the cell size and a cell is kept when at least half of
    its eight sub-voxels are filled, so the surface is not pushed outward by a whole cell."""
    vg = mesh.voxelized(0.5 * cell).fill(); M = np.asarray(vg.matrix)        # (nx, ny, nz) at cell / 2
    M = np.pad(M, [(0, s % 2) for s in M.shape])
    C = M.reshape(M.shape[0] // 2, 2, M.shape[1] // 2, 2, M.shape[2] // 2, 2).sum((1, 3, 5)) >= 4
    origin = np.asarray(vg.transform)[:3, 3] - 0.25 * cell
    return PS.grid_tets(C.shape[0], C.shape[1], C.shape[2], cell, origin=origin, keep=np.transpose(C, (2, 1, 0)))


def split_by_force(Fz, thr=4.0, pre=5, post=4, minlen=4):
    on = (Fz - np.median(Fz)) > thr; runs, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            if j - i + 1 >= minlen:
                runs.append((max(i - pre, 0), min(j + post, len(on) - 1)))
            i = j + 1
        else:
            i += 1
    return runs


def onset_height(z, f):
    """Tip height at which the measured loading branch, extended as a straight line, reaches zero force."""
    k = int(np.argmin(z)); z, f = z[: k + 1], f[: k + 1]
    m = (f > 0.15 * f.max()) & (f < 0.60 * f.max())
    if m.sum() < 3:
        return float("nan")
    c = np.polyfit(z[m], f[m], 1)
    return float(-c[1] / c[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("take"); ap.add_argument("--model", default="dataset"); ap.add_argument("--cell", type=float, default=0.005)
    ap.add_argument("--E", type=float, default=40000.0); ap.add_argument("--nu", type=float, default=0.3); ap.add_argument("--mass", type=float, required=True)
    ap.add_argument("--pokes", default="all"); ap.add_argument("--radius", type=float, default=0.010); ap.add_argument("--rod", default="cylinder")
    ap.add_argument("--substeps", type=int, default=20); ap.add_argument("--iters", type=int, default=40); ap.add_argument("--friction", type=float, default=0.5)
    ap.add_argument("--geo_scale", type=float, default=1.0); ap.add_argument("--device", default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import warp as wp
    dev = a.device or ("cuda:0" if wp.is_cuda_available() else "cpu")
    rd = json.load(open(os.path.join(a.take, "robot_data.json")))
    Vd, Fd = read_obj(sorted(glob.glob(os.path.join(a.take, "meshes", "*.obj")))[0])
    y_floor = Vd[:, 1].min() * 1e-3
    Vd = Vd * 1e-3 @ P.T; Vd[:, 2] -= y_floor
    data = trimesh.Trimesh(Vd, Fd, process=False)
    tip = np.array([r["T_WT"] for r in rd], float)[:, :3, 3] @ P.T; tip[:, 2] -= y_floor
    Fw = np.array([r["forces"] for r in rd], float)[:, :3] @ P.T
    if a.model == "dataset":
        body, reg = data, dict(iou=1.0, yaw=0.0, shift=(0.0, 0.0))
    else:
        m = trimesh.load(a.model, force="mesh")
        m = trimesh.Trimesh(np.asarray(m.vertices, float) @ P.T, np.asarray(m.faces), process=False)
        body, reg = register(m, data)
    if a.geo_scale != 1.0:                                              # uniform scale about the base centre
        Vb = np.asarray(body.vertices).copy(); c0 = np.r_[Vb[:, :2].mean(0), 0.0]
        body = trimesh.Trimesh((Vb - c0) * a.geo_scale + c0, body.faces, process=False)
    V, T = voxel_tets(body, a.cell)
    vol = PS.TetElastic(V, T).vol.sum(); rho = a.mass / vol
    fixed = V[:, 2] < V[:, 2].min() + 1e-6
    print(f"model {a.model}: placement IoU with dataset rest mesh {reg['iou']:.3f} (yaw {reg['yaw']:.0f} deg), extent {np.round(1e3*(V.max(0)-V.min(0)),1)} mm (dataset {np.round(1e3*(Vd.max(0)-Vd.min(0)),1)}), scale {a.geo_scale}")
    print(f"mesh: {len(V)} nodes, {len(T)} tets, cell {1e3*a.cell:.1f} mm, volume {1e3*vol:.3f} L, density {rho:.1f} kg/m3, pinned {int(fixed.sum())}; device {dev}; E {a.E:.0f} Pa, nu {a.nu}, substeps {a.substeps}, iters {a.iters}")
    runs = split_by_force(Fw[:, 2])
    print("pokes found from the measured force (frames, 1-based):", [(i0 + 1, i1 + 1) for i0, i1 in runs])
    sel = range(1, len(runs) + 1) if a.pokes == "all" else [int(s) for s in a.pokes.split(",")]
    out = dict(E=a.E, nu=a.nu, cell=a.cell, n_pokes=len(runs))
    for pi in sel:
        i0, i1 = runs[pi - 1]; tp = tip[i0 : i1 + 1]
        Fm = Fw[i0 : i1 + 1] - Fw[max(i0 - 3, 0) : i0 + 2].mean(0)
        # rest surface height of the model and of the dataset mesh under the tip (within the rod radius)
        zs = np.array([V[np.hypot(V[:, 0] - p[0], V[:, 1] - p[1]) < max(a.radius, a.cell)][:, 2].max(initial=0.0) for p in tp])
        zd = np.array([Vd[np.hypot(Vd[:, 0] - p[0], Vd[:, 1] - p[1]) < a.radius][:, 2].max(initial=0.0) for p in tp])
        t0 = time.time()
        r = PS.simulate_poke(V, T, a.E, a.nu, tp, a.radius, fixed, density=rho, substeps=a.substeps, iters=a.iters, settle_frames=3,
                             friction=a.friction, device=dev, rod_shape=a.rod, keep=np.arange(0, len(V), max(len(V) // 2000, 1)))
        Fs = r["force"]; depth = zs - tp[:, 2]
        m = Fs[:, 2] > 0.3
        s = float(Fs[m, 2] @ Fm[m, 2] / (Fs[m, 2] @ Fs[m, 2])) if m.sum() > 2 else float("nan")
        kpk = int(np.argmin(tp[:, 2])); z0 = onset_height(tp[:, 2], Fm[:, 2])
        k1 = int(np.argmax(Fs[:, 2] > 0.3)) if m.any() else 0
        print(f"poke {pi}: frames {i0+1}-{i1+1}, {time.time()-t0:.0f} s | tip lowest {1e3*tp[kpk,2]:.1f} mm above floor, model surface there {1e3*zs[kpk]:.1f} (dataset {1e3*zd[kpk]:.1f}) | peak F meas {Fm[:,2].max():.1f} N, sim {Fs[:,2].max():.1f} N | scale {s:.3f} -> E {s*a.E/1e3:.1f} kPa | "
              f"onset: measured force extends to zero at tip height {1e3*z0:.1f} mm, model surface {1e3*zs[k1]:.1f} mm -> real surface {1e3*(z0-zs[k1]):+.1f} mm vs model | max residual {r['residual'].max():.1e} N, min J {r['minJ'].min():.2f}")
        for key, val in (("tipz", tp[:, 2]), ("depth", depth), ("Fm", Fm), ("Fs", Fs), ("zs", zs), ("zd", zd), ("res", r["residual"]), ("frames", np.arange(i0 + 1, i1 + 2))):
            out[f"p{pi}_{key}"] = val
        out[f"p{pi}_scale"] = s; out[f"p{pi}_z0"] = z0
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        np.savez_compressed(a.out + ".npz", **out); print("saved", a.out + ".npz")


if __name__ == "__main__":
    main()
