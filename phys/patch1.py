import sys
f = sys.argv[1]; p = open(f).read()
def rep(old, new):
    global p
    assert old in p, old[:60]
    p = p.replace(old, new)
rep('''def box_mesh_from_hull(hull, cell):''', '''def footprint(hull):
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


def box_mesh_from_hull(hull, cell):''')
rep('''ap.add_argument("--device", default=None);''', '''ap.add_argument("--model_glb", default=None); ap.add_argument("--geo_scale", type=float, default=1.0)
    ap.add_argument("--device", default=None);''')
rep('''    V, T, info = box_mesh_from_hull(tk["hull"], a.cell)''', '''    hull = place_model(a.model_glb, tk["hull"]) if a.model_glb else tk["hull"]
    if a.geo_scale != 1.0:                                              # uniform scale about the footprint centre on the floor
        c0 = np.r_[footprint(hull)[1], 0.0]; hull = (hull - c0) * a.geo_scale + c0
    V, T, info = box_mesh_from_hull(hull, a.cell)''')
rep('''out[f"p{pi}_frames"] = np.arange''', '''out[f"p{pi}_tipz"] = tip[:, 2]; out["z_top"] = z_top; out[f"p{pi}_frames"] = np.arange''')
open(f, 'w').write(p); print('patched', f)
