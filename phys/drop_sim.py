"""Free drop of a soft tetrahedral body on a flat floor: explicit dynamics in Warp, same material law as the poke model.

Material    stable neo-Hookean (as in Newton VBD):  Pe = mu F + (lam + mu)(J - alpha) cof F,   alpha = 1 + mu / (lam + mu)
Relaxation  second Piola stress  S = Se + sum_i g_i (h_i - Se),   dh_i/dt = dSe/dt - h_i / tau_i
            i.e. the same kernel G(t) = 1 - sum g_i + sum g_i exp(-t / tau_i) as the poke force model; E is the instantaneous modulus
Contact     floor z = z_floor; per node a penalty normal force k_c * penetration with k_c = wc^2 * node mass; Coulomb friction as a velocity clamp
Air         effective gravity g_eff and quadratic drag -k |v| v per unit mass (both from the free-flight fit)
Time        symplectic Euler, fixed step dt (checked against the element wave-transit time)
Frames      metres, +Z up.  Body frame: box centre at the origin.  World: x = c + R X.
"""
import numpy as np
import warp as wp
from scipy.spatial import cKDTree

wp.config.quiet = True


def lame(E, nu):
    return E / (2.0 * (1.0 + nu)), E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))


def rbox_sdf(q, h, r):
    a = np.abs(q) - (h - r)
    return np.linalg.norm(np.maximum(a, 0.0), axis=1) + np.minimum(a.max(1), 0.0) - r


def altitude(V, T):
    """Smallest altitude of each tet (3 * volume / largest face area) and its volume."""
    X = V[T]; vol = np.linalg.det(X[:, 1:] - X[:, :1]) / 6.0
    fa = [0.5 * np.linalg.norm(np.cross(X[:, b] - X[:, a], X[:, c] - X[:, a]), axis=1) for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))]
    return 3.0 * vol / np.max(fa, axis=0), vol


def rounded_box_delaunay(h, r, s, seed=0, qmin=0.2, cover=0.62):
    """Unstructured tet mesh of the rounded box with node spacing about s: well-spaced points on the surface (farthest-point sampling),
    a body-centred cubic lattice inside, Delaunay tets, flat tets peeled off the boundary."""
    from scipy.spatial import Delaunay
    h = np.asarray(h, float); rng = np.random.default_rng(seed)
    u = rng.normal(size=(40000, 3)); u /= np.linalg.norm(u, axis=1)[:, None]                         # dense surface sample along rays
    lo = np.zeros(len(u)); hi = np.full(len(u), 2.0 * np.linalg.norm(h))
    for _ in range(50):
        mid = 0.5 * (lo + hi); ins = rbox_sdf(mid[:, None] * u, h, r) < 0.0
        lo = np.where(ins, mid, lo); hi = np.where(ins, hi, mid)
    S = lo[:, None] * u
    pick = [int(np.argmax(S[:, 2]))]; dmin = np.linalg.norm(S - S[pick[0]], axis=1)
    while dmin.max() > cover * s:
        k = int(np.argmax(dmin)); pick.append(k); dmin = np.minimum(dmin, np.linalg.norm(S - S[k], axis=1))
    Ps = S[pick]
    a = 2.0 * s / np.sqrt(3.0); n = int(np.ceil(h.max() / a)) + 1
    g = np.arange(-n, n + 1) * a; G = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    B = np.concatenate([G, G + 0.5 * a]); B = B[rbox_sdf(B, h, r) < -0.55 * s]
    V = np.concatenate([Ps, B]); nsurf = len(Ps)
    T = Delaunay(V).simplices.astype(np.int64)
    neg = np.linalg.det(V[T[:, 1:]] - V[T[:, :1]]) < 0; T[neg] = T[neg][:, [0, 2, 1, 3]]
    while True:                                                                                      # peel flat tets that sit on the boundary
        alt, vol = altitude(V, T); tri = boundary(T); onb = np.zeros(len(V), bool); onb[np.unique(tri)] = True
        fkey = {tuple(sorted(t)) for t in tri.tolist()}
        hasb = np.array([any(tuple(sorted(f)) in fkey for f in ((t[0], t[1], t[2]), (t[0], t[1], t[3]), (t[0], t[2], t[3]), (t[1], t[2], t[3]))) for t in T.tolist()])
        bad = hasb & (alt < qmin * s) & (T < nsurf).all(1)
        if not bad.any():
            break
        T = T[~bad]
    used = np.unique(T); remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
    return V[used], remap[T]


def make_mesh(h, r, s, q=0.25):
    """Mesh for the drop replay: nodes, tets (flat ones left out: they carry no volume and only shorten the stable time step) and the
    outer surface triangles (taken before the flat interior tets are dropped)."""
    V, T = rounded_box_delaunay(h, r, s, qmin=q); tri = boundary(T); alt, vol = altitude(V, T); keep = alt >= q * s
    used = np.unique(T[keep]); remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
    assert (remap[np.unique(tri)] >= 0).all()
    return V[used], remap[T[keep]], remap[tri], dict(dropped=int((~keep).sum()), vol_lost=float(vol[~keep].sum() / vol.sum()), min_alt=float(alt[keep].min()))


def boundary(T):
    f = np.concatenate([T[:, [0, 2, 1]], T[:, [0, 1, 3]], T[:, [0, 3, 2]], T[:, [1, 2, 3]]])      # outward for positive tets
    _, idx, cnt = np.unique(np.sort(f, 1), axis=0, return_index=True, return_counts=True)
    return f[idx[cnt == 1]]


def point_tri_dist(p, a, b, c):
    """Distance from points p (n, 3) to triangles (a, b, c) (n, 3) each (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.einsum("ij,ij->i", ab, ap); d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b; d3 = np.einsum("ij,ij->i", ab, bp); d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c; d5 = np.einsum("ij,ij->i", ab, cp); d6 = np.einsum("ij,ij->i", ac, cp)
    vc = d1 * d4 - d3 * d2; vb = d5 * d2 - d1 * d6; va = d3 * d6 - d5 * d4
    den = np.where(np.abs(va + vb + vc) > 1e-30, va + vb + vc, 1.0)
    v = vb / den; w = vc / den; q = a + ab * v[:, None] + ac * w[:, None]                           # interior
    sel = lambda m, val: np.where(m[:, None], val, q)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_ab = np.clip(d1 / (d1 - d3), 0, 1); t_ac = np.clip(d2 / (d2 - d6), 0, 1); t_bc = np.clip((d4 - d3) / ((d4 - d3) + (d5 - d6)), 0, 1)
    q = sel((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), b + (c - b) * np.nan_to_num(t_bc)[:, None])
    q = sel((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * np.nan_to_num(t_ac)[:, None])
    q = sel((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * np.nan_to_num(t_ab)[:, None])
    q = sel((d6 >= 0) & (d5 <= d6), c); q = sel((d3 >= 0) & (d4 <= d3), b); q = sel((d1 <= 0) & (d2 <= 0), a)
    return np.linalg.norm(p - q, axis=1)


def surface_dist(P, X, tri, k=10):
    """Distance from points P to the triangulated surface (nodes X, triangles tri): exact on the k triangles with the nearest centroids."""
    a, b, c = X[tri[:, 0]], X[tri[:, 1]], X[tri[:, 2]]
    idx = cKDTree((a + b + c) / 3.0).query(P, k=k)[1]
    d = np.full(len(P), np.inf)
    for j in range(k):
        d = np.minimum(d, point_tri_dist(P, a[idx[:, j]], b[idx[:, j]], c[idx[:, j]]))
    return d


@wp.kernel
def k_tets(x: wp.array(dtype=wp.vec3d), tets: wp.array2d(dtype=wp.int32), Dmi: wp.array(dtype=wp.mat33d), vol: wp.array(dtype=wp.float64),
           mu: wp.float64, lnh: wp.float64, alpha: wp.float64, nterm: int, g: wp.array(dtype=wp.float64), dec: wp.array(dtype=wp.float64),
           cf: wp.array(dtype=wp.float64), Sprev: wp.array(dtype=wp.mat33d), hist: wp.array2d(dtype=wp.mat33d), f: wp.array(dtype=wp.vec3d),
           en: wp.array(dtype=wp.float64)):
    e = wp.tid()
    i = tets[e, 0]; j = tets[e, 1]; k = tets[e, 2]; l = tets[e, 3]
    x0 = x[i]
    F = wp.matrix_from_cols(x[j] - x0, x[k] - x0, x[l] - x0) * Dmi[e]
    f0 = wp.vec3d(F[0, 0], F[1, 0], F[2, 0]); f1 = wp.vec3d(F[0, 1], F[1, 1], F[2, 1]); f2 = wp.vec3d(F[0, 2], F[1, 2], F[2, 2])
    C = wp.matrix_from_cols(wp.cross(f1, f2), wp.cross(f2, f0), wp.cross(f0, f1))                     # cofactor matrix dJ/dF
    J = wp.dot(f0, wp.cross(f1, f2))
    Pe = mu * F + (lnh * (J - alpha)) * C
    P = Pe
    if nterm > 0:
        Jc = wp.max(J, wp.float64(0.1))
        Se = (wp.transpose(C) * Pe) * (wp.float64(1.0) / Jc)                                          # second Piola stress of the elastic branch
        dS = Se - Sprev[e]
        over = wp.mat33d()
        for q in range(nterm):
            hq = dec[q] * hist[e, q] + cf[q] * dS
            hist[e, q] = hq
            over = over + g[q] * (hq - Se)
        Sprev[e] = Se
        P = Pe + F * over
    H = (P * wp.transpose(Dmi[e])) * (-vol[e])
    h1 = wp.vec3d(H[0, 0], H[1, 0], H[2, 0]); h2 = wp.vec3d(H[0, 1], H[1, 1], H[2, 1]); h3 = wp.vec3d(H[0, 2], H[1, 2], H[2, 2])
    wp.atomic_add(f, j, h1); wp.atomic_add(f, k, h2); wp.atomic_add(f, l, h3); wp.atomic_add(f, i, -(h1 + h2 + h3))
    psi = wp.float64(0.5) * mu * (wp.dot(f0, f0) + wp.dot(f1, f1) + wp.dot(f2, f2) - wp.float64(3.0)) + wp.float64(0.5) * lnh * (J - alpha) * (J - alpha) \
        - wp.float64(0.5) * lnh * (wp.float64(1.0) - alpha) * (wp.float64(1.0) - alpha)
    wp.atomic_add(en, 0, vol[e] * psi)


@wp.kernel
def k_nodes(x: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3d), f: wp.array(dtype=wp.vec3d), m: wp.array(dtype=wp.float64),
            dt: wp.float64, g_eff: wp.float64, kdrag: wp.float64, zf: wp.float64, wc2: wp.float64, mu_f: wp.float64, en: wp.array(dtype=wp.float64)):
    i = wp.tid()
    vi = v[i]
    a = f[i] / m[i] + wp.vec3d(wp.float64(0.0), wp.float64(0.0), -g_eff) - (kdrag * wp.length(vi)) * vi
    vn = vi + dt * a
    pen = zf - x[i][2]
    if pen > wp.float64(0.0):
        an = wc2 * pen
        vn = vn + wp.vec3d(wp.float64(0.0), wp.float64(0.0), dt * an)
        vt = wp.vec3d(vn[0], vn[1], wp.float64(0.0))
        s = wp.length(vt)
        if s > wp.float64(0.0):
            vn = vn - vt * (wp.min(mu_f * an * dt, s) / s)
        wp.atomic_add(en, 1, m[i] * an)                                                               # total normal contact force
        wp.atomic_add(en, 3, wp.float64(0.5) * m[i] * wc2 * pen * pen)                                # penalty energy
    v[i] = vn
    x[i] = x[i] + dt * vn
    f[i] = wp.vec3d()
    wp.atomic_add(en, 2, wp.float64(0.5) * m[i] * wp.dot(vn, vn))                                     # kinetic energy


class DropSim:
    def __init__(self, V, T, mass, device="cpu", tri=None):
        """tri: outer surface triangles (default: boundary faces of T; pass it when flat interior tets were left out of T)."""
        self.V = np.asarray(V, float); self.T = np.asarray(T); self.device = device
        Dm = np.transpose(self.V[self.T[:, 1:]] - self.V[self.T[:, :1]], (0, 2, 1))
        vol = np.linalg.det(Dm) / 6.0; assert vol.min() > 0
        self.rho = mass / vol.sum(); self.vol = vol
        m = np.zeros(len(self.V)); np.add.at(m, self.T.ravel(), np.repeat(self.rho * vol / 4.0, 4)); self.m = m; assert m.min() > 0
        self.mass = mass
        self.com = (m[:, None] * self.V).sum(0) / m.sum(); self.tri = boundary(self.T) if tri is None else np.asarray(tri); self.surf = np.unique(self.tri)
        ta = 0.5 * np.linalg.norm(np.cross(self.V[self.tri[:, 1]] - self.V[self.tri[:, 0]], self.V[self.tri[:, 2]] - self.V[self.tri[:, 0]]), axis=1)
        ms = np.zeros(len(self.V)); np.add.at(ms, self.tri.ravel(), np.repeat(ta / 3.0, 3)); self.m_skin = ms * mass / ta.sum()   # all mass in the skin
        # smallest element altitude (3 * volume / largest face area) for the stable step
        X = self.V[self.T]; fa = [0.5 * np.linalg.norm(np.cross(X[:, b] - X[:, a], X[:, c] - X[:, a]), axis=1) for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))]
        self.alt = float((3.0 * vol / np.max(fa, axis=0)).min())
        d = device
        self.tets = wp.array(self.T.astype(np.int32), dtype=wp.int32, device=d); self.Dmi = wp.array(np.linalg.inv(Dm), dtype=wp.mat33d, device=d)
        self.wvol = wp.array(vol, dtype=wp.float64, device=d)

    def masses(self, skin_frac=0.0):
        """Node masses when a fraction skin_frac of the total mass sits in a thin surface layer (rest: uniform foam)."""
        return (1.0 - skin_frac) * self.m + skin_frac * self.m_skin

    def inertia(self, skin_frac=0.0):
        m = self.masses(skin_frac); X = self.V - (m[:, None] * self.V).sum(0) / m.sum()
        return np.eye(3) * (m * (X**2).sum(1)).sum() - (X * m[:, None]).T @ X

    def dt_stable(self, E, nu, skin_frac=0.0):
        mu, lam = lame(E, nu)
        return self.alt / np.sqrt((lam + 2.0 * mu) / (self.rho * (1.0 - skin_frac)))

    def run(self, E, nu, terms, mu_f, c0, R0, v0, w0, n_frames, z_floor=0.0, g_eff=9.81, kdrag=0.0, fps=60.0, dt=2.5e-5, wc=2.0e4, diag=20,
            keep=None, skin_frac=0.0):
        """Start: rigid body at centre c0, orientation R0 (body -> world), centre velocity v0, spin w0 (world). Frame 0 is the start.
        Returns x (n_frames, n_keep, 3), and diagnostics sampled every `diag` steps: t, energies (elastic of the instantaneous branch,
        kinetic, penalty), normal contact force."""
        d = self.device; mu, lam = lame(E, nu); lnh = lam + mu; alpha = 1.0 + mu / lnh
        sub = int(np.ceil(1.0 / fps / dt)); dt = 1.0 / fps / sub
        assert dt < 0.5 * self.dt_stable(E, nu, skin_frac), "time step too large for this stiffness and mesh"
        assert dt * wc < 1.0
        terms = [(float(g), float(t)) for g, t in terms]; nt = len(terms)
        g = wp.array([t[0] for t in terms] or [0.0], dtype=wp.float64, device=d)
        dec = wp.array([np.exp(-dt / t[1]) for t in terms] or [0.0], dtype=wp.float64, device=d)
        cf = wp.array([(1.0 - np.exp(-dt / t[1])) / (dt / t[1]) for t in terms] or [0.0], dtype=wp.float64, device=d)
        ne = len(self.T)
        Sprev = wp.zeros(ne, dtype=wp.mat33d, device=d); hist = wp.zeros((ne, max(nt, 1)), dtype=wp.mat33d, device=d)
        mn = self.masses(skin_frac); wm = wp.array(mn, dtype=wp.float64, device=d); com = (mn[:, None] * self.V).sum(0) / mn.sum()
        x0 = np.asarray(c0, float) + (self.V - com) @ np.asarray(R0, float).T
        vel = np.asarray(v0, float) + np.cross(np.asarray(w0, float), x0 - np.asarray(c0, float))
        x = wp.array(x0, dtype=wp.vec3d, device=d); v = wp.array(vel, dtype=wp.vec3d, device=d); f = wp.zeros(len(self.V), dtype=wp.vec3d, device=d)
        en = wp.zeros(4, dtype=wp.float64, device=d)
        keep = np.arange(len(self.V)) if keep is None else np.asarray(keep)
        X = np.zeros((n_frames, len(keep), 3)); X[0] = x0[keep]; D = []
        step = 0
        for k in range(1, n_frames):
            for _ in range(sub):
                rec = step % diag == 0
                if rec:
                    en.zero_()
                wp.launch(k_tets, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, mu, lnh, alpha, nt, g, dec, cf, Sprev, hist, f, en], device=d)
                wp.launch(k_nodes, dim=len(self.V), inputs=[x, v, f, wm, dt, g_eff, kdrag, z_floor, wc * wc, mu_f, en], device=d)
                if rec:
                    e = en.numpy(); D.append((step * dt, e[0], e[2], e[3], e[1]))
                step += 1
            X[k] = x.numpy()[keep]
        D = np.array(D)
        return dict(x=X, t=D[:, 0], e_el=D[:, 1], e_kin=D[:, 2], e_pen=D[:, 3], fn=D[:, 4], dt=dt)
