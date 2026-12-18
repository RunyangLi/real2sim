"""Generate all shapes: surface mesh -> checks/remesh -> fTetWild -> tet quality. Output: ROOT/shapes/<id>/
usage: python gen_shapes.py [seed]"""
import os, sys, json, time, numpy as np, trimesh
from common import ROOT, tetwild, surface_tris, tet_signed_vol, orient_tets

OUT = f"{ROOT}/shapes"; os.makedirs(OUT, exist_ok=True)
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 20261216
rng = np.random.default_rng(SEED)
cm = 0.01


def ear_clip(P):
    """triangulate a simple CCW polygon (n,2) -> (m,3) indices"""
    idx = list(range(len(P))); tris = []
    def area(a, b, c): return (P[b, 0] - P[a, 0]) * (P[c, 1] - P[a, 1]) - (P[b, 1] - P[a, 1]) * (P[c, 0] - P[a, 0])
    def inside(p, a, b, c):
        d1, d2, d3 = area2(p, a, b), area2(p, b, c), area2(p, c, a)
        return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))
    def area2(p, a, b): return (P[a, 0] - p[0]) * (P[b, 1] - p[1]) - (P[a, 1] - p[1]) * (P[b, 0] - p[0])
    guard = 0
    while len(idx) > 3 and guard < 100000:
        guard += 1; n = len(idx); best = None
        for k in range(n):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % n]
            if area(a, b, c) <= 1e-12:
                continue
            if any(inside(P[j], a, b, c) for j in idx if j not in (a, b, c)):
                continue
            # prefer the fattest ear
            e = [np.linalg.norm(P[a] - P[b]), np.linalg.norm(P[b] - P[c]), np.linalg.norm(P[c] - P[a])]
            q = area(a, b, c) / (max(e) ** 2)
            if best is None or q > best[0]:
                best = (q, k, (a, b, c))
        if best is None:
            raise RuntimeError("ear clipping failed")
        tris.append(best[2]); idx.pop(best[1])
    tris.append(tuple(idx)); return np.array(tris)


def extrude(P, h):
    """CCW polygon (n,2) extruded along z from 0 to h -> trimesh"""
    n = len(P); T = ear_clip(P)
    V = np.concatenate([np.c_[P, np.zeros(n)], np.c_[P, np.full(n, h)]])
    F = [T[:, ::-1], T + n]
    for i in range(n):
        j = (i + 1) % n; F.append([[i, j, n + j], [i, n + j, n + i]])
    m = trimesh.Trimesh(V, np.concatenate([np.asarray(f).reshape(-1, 3) for f in F]), process=True)
    m.fix_normals(); return m


def revolve_profile(rz, sections=96):
    return trimesh.creation.revolve(np.asarray(rz), sections=sections)


def make(kind, dims):
    if kind in ("cube", "box"):
        m = trimesh.creation.box(extents=dims)
    elif kind == "cyl_up":
        d, h = dims; m = revolve_profile([[0, 0], [d / 2, 0], [d / 2, h], [0, h]])
    elif kind == "cyl_lying":
        d, h = dims; m = revolve_profile([[0, 0], [d / 2, 0], [d / 2, h], [0, h]])
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    elif kind == "hemisphere":
        r = dims[0] / 2; t = np.linspace(0, np.pi / 2, 48)
        m = revolve_profile(np.r_[[[0, 0]], np.c_[r * np.cos(t), r * np.sin(t)]])
    elif kind == "sphere":
        m = trimesh.creation.icosphere(subdivisions=4, radius=dims[0] / 2)
    elif kind == "pyramid":
        b, h = dims; pts = np.array([[-b / 2, -b / 2, 0], [b / 2, -b / 2, 0], [b / 2, b / 2, 0], [-b / 2, b / 2, 0], [0, 0, h]])
        m = trimesh.convex.convex_hull(pts)
    elif kind == "pyramid_rect":
        bx, by, h = dims; pts = np.array([[-bx / 2, -by / 2, 0], [bx / 2, -by / 2, 0], [bx / 2, by / 2, 0], [-bx / 2, by / 2, 0], [0, 0, h]])
        m = trimesh.convex.convex_hull(pts)
    elif kind == "heart":
        W, D, H = dims; t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        x = 16 * np.sin(t) ** 3; y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
        P = np.c_[x, y]; P = (P - P.min(0)) / np.ptp(P, 0) * [W, H]
        if np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]) < 0:
            P = P[::-1]
        m = extrude(P, D)   # outline W x H in the x-y plane, thickness D along z (lying flat)
    elif kind == "torus":
        R, r = dims; m = trimesh.creation.torus(major_radius=R, minor_radius=r, major_sections=96, minor_sections=48)
    elif kind == "lblock":
        a, b, w, h = dims; P = np.array([[0, 0], [a, 0], [a, w], [w, w], [w, b], [0, b]], float)
        m = extrude(P, h)
    else:
        raise ValueError(kind)
    m = trimesh.Trimesh(m.vertices, m.faces, process=True); m.merge_vertices(); m.fix_normals()
    c = (m.bounds[0] + m.bounds[1]) / 2; m.apply_translation([-c[0], -c[1], -m.bounds[0][2]])
    return m


def tri_angles(V, F):
    A = V[F]; ang = []
    for i in range(3):
        u = A[:, (i + 1) % 3] - A[:, i]; v = A[:, (i + 2) % 3] - A[:, i]
        ang.append(np.degrees(np.arccos(np.clip((u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-30), -1, 1))))
    return np.min(ang, 0)


def tri_tri_intersect_count(V, F):
    """count pairs of non-adjacent triangles that intersect (segment-triangle tests both ways)"""
    A = V[F]; lo = A.min(1) - 1e-12; hi = A.max(1) + 1e-12
    order = np.argsort(lo[:, 0]); lo, hi = lo[order], hi[order]; Fo = F[order]
    end = np.searchsorted(lo[:, 0], hi[:, 0], side="right")
    cnt = end - np.arange(len(F)) - 1; cnt[cnt < 0] = 0
    if cnt.sum() == 0:
        return 0
    ii = np.repeat(np.arange(len(F)), cnt); jj = ii + 1 + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    ok = (lo[jj, 1] <= hi[ii, 1]) & (lo[ii, 1] <= hi[jj, 1]) & (lo[jj, 2] <= hi[ii, 2]) & (lo[ii, 2] <= hi[jj, 2])
    pairs = np.stack([order[ii[ok]], order[jj[ok]]], 1)
    if len(pairs) == 0:
        return 0
    i, j = pairs[:, 0], pairs[:, 1]
    share = (F[i][:, :, None] == F[j][:, None, :]).any((1, 2)); i, j = i[~share], j[~share]
    if len(i) == 0:
        return 0
    def seg_tri(P0, P1, T):
        e1 = T[:, 1] - T[:, 0]; e2 = T[:, 2] - T[:, 0]; d = P1 - P0; h = np.cross(d, e2); a = (e1 * h).sum(1)
        ok = np.abs(a) > 1e-14; f = 1 / np.where(ok, a, 1); s = P0 - T[:, 0]; u = f * (s * h).sum(1); q = np.cross(s, e1)
        v = f * (d * q).sum(1); t = f * (e2 * q).sum(1)
        return ok & (u > 1e-9) & (v > 1e-9) & (u + v < 1 - 1e-9) & (t > 1e-9) & (t < 1 - 1e-9)
    hit = np.zeros(len(i), bool)
    for a_, b_ in ((i, j), (j, i)):
        T = A[b_]
        for k in range(3):
            hit |= seg_tri(A[a_][:, k], A[a_][:, (k + 1) % 3], T)
    return int(hit.sum())


def surface_report(m):
    ang = tri_angles(m.vertices, m.faces)
    return dict(watertight=bool(m.is_watertight), winding=bool(m.is_winding_consistent), volume=float(m.volume),
                n_faces=int(len(m.faces)), min_angle_deg=float(ang.min()), frac_angle_lt10=float((ang < 10).mean()),
                self_intersections=tri_tri_intersect_count(np.asarray(m.vertices), np.asarray(m.faces)))


def remesh(m, h):
    """isotropic-ish remesh: tetwild at edge h, take the boundary surface (closed, manifold, near-uniform)"""
    V, T = tetwild(m.vertices, m.faces, edge_length_abs=h, eps=2e-4)
    F = surface_tris(T); used = np.unique(F); rm = -np.ones(len(V), int); rm[used] = np.arange(len(used))
    r = trimesh.Trimesh(V[used], rm[F], process=True); r.fix_normals(); return r


def tet_quality(V, T):
    P = V[T]; faces = [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)]
    N = []
    for f in faces:
        n = np.cross(P[:, f[1]] - P[:, f[0]], P[:, f[2]] - P[:, f[0]]); N.append(n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-30))
    dih = []
    for a in range(4):
        for b in range(a + 1, 4):
            dih.append(np.degrees(np.pi - np.arccos(np.clip((N[a] * N[b]).sum(1), -1, 1))))
    dih = np.stack(dih, 1); vol = tet_signed_vol(V, T)
    E = [np.linalg.norm(P[:, a] - P[:, b], axis=1) for a in range(4) for b in range(a + 1, 4)]
    lmax = np.max(E, 0); area = sum(np.linalg.norm(np.cross(P[:, f[1]] - P[:, f[0]], P[:, f[2]] - P[:, f[0]]), axis=1) / 2 for f in faces)
    rin = 3 * vol / area; aspect = lmax / (2 * np.sqrt(6) * rin)   # 1 for the regular tet
    mind = dih.min(1)
    return dict(n_tets=int(len(T)), n_verts=int(len(V)), min_volume=float(vol.min()), all_positive=bool((vol > 0).all()),
                min_dihedral_deg=float(mind.min()), frac_min_dihedral_lt5=float((mind < 5).mean()), frac_min_dihedral_lt10=float((mind < 10).mean()),
                dihedral_pct=[float(np.percentile(mind, q)) for q in (1, 5, 25, 50)],
                aspect_max=float(aspect.max()), aspect_pct=[float(np.percentile(aspect, q)) for q in (50, 95, 99)],
                hist_min_dihedral=np.histogram(mind, bins=[0, 5, 10, 15, 20, 30, 40, 50, 60, 70.6])[0].tolist())


def tet_for_target(m, nv_lo=2000, nv_hi=5000, nv_target=3200):
    vol = m.volume; h = (vol / (nv_target / 5.5)) ** (1 / 3) * 1.2
    for it in range(12):
        V, T = tetwild(m.vertices, m.faces, edge_length_abs=h, eps=1e-3)
        q = tet_quality(V, T)
        if nv_lo <= len(V) <= nv_hi and q["all_positive"] and q["frac_min_dihedral_lt5"] <= 0.01:
            return V, T, q, h, it
        if len(V) < nv_lo or len(V) > nv_hi:
            h *= (len(V) / nv_target) ** (1 / 3)
        else:  # bad quality: retry with a slightly different size
            h *= 0.97
    raise RuntimeError(f"tet target not reached: nv={len(V)} q={q}")


def spec_list():
    L = []
    u = lambda a, b: float(rng.uniform(a, b)) * cm
    for k in range(4):
        e = u(8, 22); L.append(("A", f"A_cube_{k}", "cube", (e, e, e), None))
    k = 0
    while k < 4:
        d = sorted([u(6, 22) for _ in range(3)])
        if d[2] / d[0] <= 3:
            L.append(("A", f"A_box_{k}", "box", tuple(rng.permutation(d)), None)); k += 1
    for k in range(4):
        L.append(("A", f"A_cyl_{k}", "cyl_up" if k < 2 else "cyl_lying", (u(8, 14), u(10, 30)), None))
    for k in range(4):
        L.append(("A", f"A_hemi_{k}", "hemisphere", (u(10, 18),), None))
    for k in range(4):
        L.append(("A", f"A_pyr_{k}", "pyramid", (u(10, 18), u(5, 10)), None))
    for k in range(4):
        L.append(("A", f"A_sphere_{k}", "sphere", (u(8, 18),), None))
    L += [("B", "B_foam_dice", "cube", (0.155,) * 3, 37.6), ("B", "B_plush_dice", "cube", (0.22,) * 3, 31.9),
          ("B", "B_foam_cylinder", "cyl_up", (0.12, 0.29), 46.6), ("B", "B_printed_cylinder", "cyl_up", (0.10, 0.20), 142.0),
          ("B", "B_printed_pyramid", "pyramid_rect", (0.145, 0.145, 0.07), 97.8)]
    L += [("C", "C_hemisphere", "hemisphere", (0.15,), 46.4), ("C", "C_heart", "heart", (0.16, 0.09, 0.10), None),
          ("C", "C_torus", "torus", (0.055, 0.025), None), ("C", "C_lblock", "lblock", (0.16, 0.12, 0.06, 0.08), None)]
    return L


if __name__ == "__main__":
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    summary = {}
    for grp, sid, kind, dims, rho in spec_list():
        if only and sid not in only:
            continue
        d = f"{OUT}/{sid}"; os.makedirs(d, exist_ok=True)
        if os.path.exists(f"{d}/quality.json"):
            summary[sid] = json.load(open(f"{d}/quality.json")); print("skip", sid); continue
        t0 = time.time(); m = make(kind, dims); m.export(f"{d}/surface_input.ply")
        rep0 = surface_report(m); remeshed = False
        if not (rep0["watertight"] and rep0["winding"] and rep0["self_intersections"] == 0 and rep0["min_angle_deg"] >= 10):
            h0 = (m.area / 4000) ** 0.5; m = remesh(m, h0); remeshed = True
        rep1 = surface_report(m)
        if not (rep1["watertight"] and rep1["winding"] and rep1["self_intersections"] == 0):
            raise SystemExit(f"{sid}: surface still bad {rep1}")
        m.export(f"{d}/surface.ply")
        V, T, q, h, it = tet_for_target(m)
        Fs = surface_tris(T)
        np.savez_compressed(f"{d}/tetmesh.npz", V=V.astype(np.float64), T=T.astype(np.int32), F=Fs.astype(np.int32))
        trimesh.Trimesh(V, Fs, process=False).export(f"{d}/tet_surface.ply")
        info = dict(id=sid, group=grp, kind=kind, dims_m=[float(x) for x in dims], density_kgm3=rho, surface_input=rep0, remeshed=remeshed,
                    surface=rep1, tetwild_edge_m=float(h), tetwild_tries=it + 1, tet=q, bbox_m=np.ptp(V, 0).tolist(), volume_m3=float(tet_signed_vol(V, T).sum()),
                    secs=round(time.time() - t0, 1))
        json.dump(info, open(f"{d}/quality.json", "w"), indent=1); summary[sid] = info
        print(sid, "nv", len(V), "nt", len(T), "mindih", round(q["min_dihedral_deg"], 2), "lt5", round(q["frac_min_dihedral_lt5"], 4), "remeshed", remeshed, flush=True)
    json.dump(summary, open(f"{OUT}/shapes_summary.json", "w"), indent=1)
    print("SHAPES_DONE", len(summary))
