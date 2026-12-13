"""Stage 1 mesh variants: the production rounded-box generator (drop_sim.rounded_box_delaunay / make_mesh) with a spatially varying
node spacing s(x). Same outer shape (half sizes H, edge radius RAD), same steps: well-spaced surface points (farthest-point sampling,
spacing measured in units of the local s), body-centred cubic lattices inside, Delaunay, flat boundary tets peeled, flat tets dropped.

Size field  s(x) = s_fine inside the refinement region, growing linearly to s_coarse over a transition width w outside it.
Region      a union of capsules (line segments with a radius) in body coordinates.
Interior    one BCC lattice per size level s_fine * 1.5**k (capped at s_coarse); a lattice point is kept where its level matches s(x);
            points closer than 0.55 of the local spacing to a finer point are removed.
Without a region (s_fine = s_coarse) the production generator is called unchanged.
"""
import numpy as np
from scipy.spatial import Delaunay, cKDTree
import drop_sim as DS


def seg_dist(P, a, b):
    ab = b - a; t = np.clip(((P - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


class SizeField:
    def __init__(self, segs, radius, s_fine, s_coarse, width):
        self.segs = [(np.asarray(a, float), np.asarray(b, float)) for a, b in segs]
        self.R, self.sf, self.sc, self.w = float(radius), float(s_fine), float(s_coarse), float(width)

    def dist(self, P):
        d = np.full(len(P), np.inf)
        for a, b in self.segs:
            d = np.minimum(d, seg_dist(P, a, b))
        return np.maximum(d - self.R, 0.0)

    def __call__(self, P):
        return self.sf + (self.sc - self.sf) * np.clip(self.dist(P) / self.w, 0.0, 1.0)


def _surface_points(h, r, sfun, smin, s0, cover, seed):
    rng = np.random.default_rng(seed)

    def project(u):
        lo = np.zeros(len(u)); hi = np.full(len(u), 2.0 * np.linalg.norm(h))
        for _ in range(50):
            mid = 0.5 * (lo + hi); ins = DS.rbox_sdf(mid[:, None] * u, h, r) < 0.0
            lo = np.where(ins, mid, lo); hi = np.where(ins, hi, mid)
        return lo[:, None] * u

    u = rng.normal(size=(40000, 3)); u /= np.linalg.norm(u, axis=1)[:, None]
    S = project(u)
    # extra dense samples where the local spacing is below the coarse one (sample spacing about smin / 4 there)
    need = int(min(4.0e6, 40000 * (s0 / smin) ** 2 * 0.6))
    extra = []
    for _ in range(max(1, need // 400000)):
        u = rng.normal(size=(400000, 3)); u /= np.linalg.norm(u, axis=1)[:, None]; q = project(u); s = sfun(q)
        extra.append(q[s < 0.999 * s0])
    S = np.concatenate([S] + extra)
    sl = sfun(S)
    pick = [int(np.argmax(S[:, 2]))]; dmin = np.linalg.norm(S - S[pick[0]], axis=1)
    while True:
        k = int(np.argmax(dmin / sl))
        if dmin[k] <= cover * sl[k]:
            break
        pick.append(k); dmin = np.minimum(dmin, np.linalg.norm(S - S[k], axis=1))
    return S[pick]


def _lattice(h, a, off):
    n = int(np.ceil(h.max() / a)) + 1
    g = np.arange(-n, n + 1) * a + off; G = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    return np.concatenate([G, G + 0.5 * a])


def variable_mesh(h, r, field, seed=0, cover=0.62, qmin=0.2, q=0.25):
    """Returns V, T, tri, info for a size field (SizeField). Flat tets: altitude below q * s(centroid) are left out of T (as make_mesh)."""
    h = np.asarray(h, float); s0, sf = field.sc, field.sf
    Ps = _surface_points(h, r, field, sf, s0, cover, seed); nsurf = len(Ps)
    levels = []; s = sf
    while s < s0 - 1e-12:
        levels.append(s); s *= 1.5
    levels.append(s0); levels = sorted(set(min(x, s0) for x in levels))
    B, L = [], []
    for k, sk in enumerate(levels):
        P = _lattice(h, 2.0 * sk / np.sqrt(3.0), 0.0)
        sl = field(P)
        lo = levels[k]; hi = levels[k + 1] if k + 1 < len(levels) else np.inf
        keep = (sl >= lo - 1e-12) & (sl < hi) & (DS.rbox_sdf(P, h, r) < -0.55 * sl)
        B.append(P[keep]); L.append(np.full(keep.sum(), k))
    B = np.concatenate(B); L = np.concatenate(L)
    # thin: an interior point is dropped when a surface point or a finer interior point is closer than 0.55 of its local spacing
    sB = field(B); allP = np.concatenate([Ps, B]); lev = np.concatenate([np.full(nsurf, -1), L])
    tree = cKDTree(allP); drop = np.zeros(len(allP), bool)
    pairs = tree.query_pairs(0.6 * s0, output_type="ndarray")
    if len(pairs):
        i, j = pairs[:, 0], pairs[:, 1]; d = np.linalg.norm(allP[i] - allP[j], axis=1)
        sloc = np.minimum(np.r_[np.full(nsurf, np.inf), sB][i], np.r_[np.full(nsurf, np.inf), sB][j])
        sloc = np.where(np.isinf(sloc), field(0.5 * (allP[i] + allP[j])), sloc)
        close = d < 0.55 * sloc
        for a_, b_ in pairs[close]:
            if drop[a_] or drop[b_]:
                continue
            la, lb = lev[a_], lev[b_]
            if la == lb:
                continue                                   # same lattice: spacing is regular already
            drop[b_ if lb > la else a_] = True            # keep surface points and finer levels
    V = allP[~drop]; nsurf_k = int((~drop[:nsurf]).sum()); assert nsurf_k == nsurf
    T = Delaunay(V).simplices.astype(np.int64)
    neg = np.linalg.det(V[T[:, 1:]] - V[T[:, :1]]) < 0; T[neg] = T[neg][:, [0, 2, 1, 3]]
    while True:
        alt, vol = DS.altitude(V, T); tri = DS.boundary(T); sc = field(V[T].mean(1))
        fkey = {tuple(sorted(t)) for t in tri.tolist()}
        hasb = np.array([any(tuple(sorted(f)) in fkey for f in ((t[0], t[1], t[2]), (t[0], t[1], t[3]), (t[0], t[2], t[3]), (t[1], t[2], t[3]))) for t in T.tolist()])
        bad = hasb & (alt < qmin * sc) & (T < nsurf).all(1)
        if not bad.any():
            break
        T = T[~bad]
    used = np.unique(T); remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used)); V, T = V[used], remap[T]
    tri = DS.boundary(T); alt, vol = DS.altitude(V, T); sc = field(V[T].mean(1)); keep = alt >= q * sc
    used = np.unique(T[keep]); remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
    assert (remap[np.unique(tri)] >= 0).all()
    V2, T2, tri2 = V[used], remap[T[keep]], remap[tri]
    alt2, vol2 = DS.altitude(V2, T2); sc2 = field(V2[T2].mean(1))
    E = np.unique(np.sort(np.concatenate([tri2[:, [0, 1]], tri2[:, [1, 2]], tri2[:, [0, 2]]]), 1), axis=0)
    euler = len(np.unique(tri2)) - len(E) + len(tri2)
    sd = DS.rbox_sdf(V2[np.unique(tri2)], h, r)
    edge_len = np.linalg.norm(V2[T2][:, [0, 0, 0, 1, 1, 2]] - V2[T2][:, [1, 2, 3, 2, 3, 3]], axis=2).mean(1)
    fine = sc2 < sf + 1e-9
    info = dict(nodes=len(V2), tets=len(T2), tris=len(tri2), dropped=int((~keep).sum()), vol_lost=float(vol[~keep].sum() / vol.sum()),
                min_alt_mm=1e3 * float(alt2.min()), min_alt_rel=float((alt2 / sc2).min()), euler=int(euler), surf_sdf_max_mm=1e3 * float(np.abs(sd).max()),
                mean_edge_fine_mm=1e3 * float(edge_len[fine].mean()) if fine.any() else None, tets_fine=int(fine.sum()), levels_mm=[1e3 * x for x in levels])
    return V2, T2, tri2, info
