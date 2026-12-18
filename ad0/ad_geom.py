"""ad0 geometry: test mesh, surface, normal-displacement parameterisation with harmonic extension, surface Laplacian,
point sampling and point-to-plane correspondences (computed outside the tape, frozen between correspondence updates)."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.spatial import cKDTree


def cube_mesh(n=8, L=0.1):
    """Structured tet mesh of a cube (6 tets per cell, positive volumes)."""
    g = np.linspace(0.0, L, n); X = np.array([[x, y, z] for x in g for y in g for z in g]); idx = lambda a, b, c: (a * n + b) * n + c; T = []
    for a in range(n - 1):
        for b in range(n - 1):
            for c in range(n - 1):
                v = [idx(a + p, b + q, c + r) for p in (0, 1) for q in (0, 1) for r in (0, 1)]
                for pa in ((1, 3), (1, 5), (2, 3), (2, 6), (4, 5), (4, 6)):
                    T.append([v[0], v[pa[0]], v[pa[1]], v[7]])
    T = np.array(T, np.int64); Xt = X[T]; vol = np.linalg.det(np.transpose(Xt[:, 1:] - Xt[:, :1], (0, 2, 1))); T[vol < 0] = T[vol < 0][:, [0, 2, 1, 3]]
    return X, T


def surface(X, T):
    """Boundary triangles (outward), surface node ids."""
    faces = {}
    for e, t in enumerate(T):
        for o in range(4):
            f = tuple(np.delete(t, o)); key = tuple(sorted(f)); faces.setdefault(key, []).append((f, t[o]))
    tri = []
    for key, lst in faces.items():
        if len(lst) == 1:
            (a, b, c), o = lst[0]; n = np.cross(X[b] - X[a], X[c] - X[a])
            tri.append((a, c, b) if n @ (X[o] - X[a]) > 0 else (a, b, c))
    tri = np.array(tri, np.int64); return tri, np.unique(tri)


def vertex_normals(X, tri, surf):
    n = np.cross(X[tri[:, 1]] - X[tri[:, 0]], X[tri[:, 2]] - X[tri[:, 0]]); N = np.zeros_like(X)
    for k in range(3):
        np.add.at(N, tri[:, k], n)
    N = N[surf]; return N / np.linalg.norm(N, axis=1, keepdims=True)


def graph_laplacian(n, edges):
    i, j = edges[:, 0], edges[:, 1]; A = sp.coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr(); A.data[:] = 1.0
    return (sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()


class Param:
    """Rest nodes X(a) = X0 + E D a: a = normal displacement per surface node, interior nodes by harmonic extension of the surface displacement."""

    def __init__(self, X0, T, tri):
        self.X0 = np.asarray(X0, float); self.T = T; self.tri = tri; self.surf = np.unique(tri); nn = len(X0); self.nn = nn
        self.inner = np.setdiff1d(np.arange(nn), self.surf); self.ns = len(self.surf); self.N = vertex_normals(self.X0, tri, self.surf)
        e = np.concatenate([T[:, [a, b]] for a in range(4) for b in range(a + 1, 4)]); e = np.unique(np.sort(e, 1), axis=0); L = graph_laplacian(nn, e)
        self.L_II = L[self.inner][:, self.inner].tocsc(); self.L_IS = L[self.inner][:, self.surf].tocsr(); self.lu = spl.splu(self.L_II)
        loc = -np.ones(nn, np.int64); loc[self.surf] = np.arange(self.ns); te = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        te = np.unique(np.sort(loc[te], 1), axis=0); self.Lap = graph_laplacian(self.ns, te)                 # surface Laplacian on a

    def nodes(self, a):
        US = self.N * np.asarray(a)[:, None]; X = self.X0.copy(); X[self.surf] += US
        if len(self.inner):
            X[self.inner] += np.stack([self.lu.solve(-(self.L_IS @ US[:, c])) for c in range(3)], 1)
        return X

    def grad_a(self, gX):
        """Chain rule through X(a): gS + (dU_I/dU_S)^T gI, then the normal projection."""
        gS = gX[self.surf].copy()
        if len(self.inner):
            w = np.stack([self.lu.solve(gX[self.inner, c], trans="T") for c in range(3)], 1); gS -= np.stack([self.L_IS.T @ w[:, c] for c in range(3)], 1)
        return (gS * self.N).sum(1)


def tri_area(Xs, tri):
    return 0.5 * np.linalg.norm(np.cross(Xs[tri[:, 1]] - Xs[tri[:, 0]], Xs[tri[:, 2]] - Xs[tri[:, 0]]), axis=1)


def sample_points(Xs, tri, n, rng, zf, tip=None, ax=None, keep_out=0.015, bottom=0.002):
    """Area-weighted points on the surface Xs (all nodes), minus points within `bottom` of the table and the rod neighbourhood (as agent0 a0_scen.sample)."""
    A = tri_area(Xs, tri); out = []; got = 0
    while got < n:
        i = rng.choice(len(tri), 4 * n, p=A / A.sum()); u = rng.random((4 * n, 2)); m = u.sum(1) > 1; u[m] = 1 - u[m]
        p = Xs[tri[i, 0]] + u[:, :1] * (Xs[tri[i, 1]] - Xs[tri[i, 0]]) + u[:, 1:] * (Xs[tri[i, 2]] - Xs[tri[i, 0]]); keep = p[:, 2] > zf + bottom
        if tip is not None:
            up = ax if ax[2] > 0 else -ax; a = (p - tip) @ up; perp = np.linalg.norm(p - tip - a[:, None] * up, axis=1); keep &= ~((perp < keep_out) & (a > -keep_out))
        out.append(p[keep]); got += keep.sum()
    return np.concatenate(out)[:n]


def _bary_closest(p, a, b, c):
    """Barycentric coordinates of the closest point of triangle (a, b, c) to p (Ericson, vectorised)."""
    ab = b - a; ac = c - a; ap = p - a; d1 = (ab * ap).sum(1); d2 = (ac * ap).sum(1); bp = p - b; d3 = (ab * bp).sum(1); d4 = (ac * bp).sum(1)
    cp = p - c; d5 = (ab * cp).sum(1); d6 = (ac * cp).sum(1); vc = d1 * d4 - d3 * d2; vb = d5 * d2 - d1 * d6; va = d3 * d6 - d5 * d4
    den = va + vb + vc; den = np.where(np.abs(den) < 1e-30, 1e-30, den); v = vb / den; w = vc / den; W = np.stack([1 - v - w, v, w], 1)
    sd = lambda x: np.where(np.abs(x) < 1e-30, 1e-30, x); z = np.zeros_like(d1); o = np.ones_like(d1)
    t = d1 / sd(d1 - d3); m = (vc <= 0) & (d1 >= 0) & (d3 <= 0); W[m] = np.stack([1 - t, t, z], 1)[m]
    t = d2 / sd(d2 - d6); m = (vb <= 0) & (d2 >= 0) & (d6 <= 0); W[m] = np.stack([1 - t, z, t], 1)[m]
    e = (d4 - d3) + (d5 - d6); t = (d4 - d3) / sd(e); m = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0); W[m] = np.stack([z, 1 - t, t], 1)[m]
    m = (d1 <= 0) & (d2 <= 0); W[m] = np.stack([o, z, z], 1)[m]; m = (d3 >= 0) & (d4 <= d3); W[m] = np.stack([z, o, z], 1)[m]; m = (d6 >= 0) & (d5 <= d6); W[m] = np.stack([z, z, o], 1)[m]
    return W


def correspond(Xs, tri, P, k=8):
    """Closest triangle of the surface Xs for every point. -> dict(tri index, barycentric w, unit normal of that triangle). Frozen afterwards."""
    cen = Xs[tri].mean(1); _, cand = cKDTree(cen).query(P, k=k); n, K = cand.shape
    A = Xs[tri[cand, 0]].reshape(-1, 3); B = Xs[tri[cand, 1]].reshape(-1, 3); C = Xs[tri[cand, 2]].reshape(-1, 3); Pk = np.repeat(P, K, 0)
    W = _bary_closest(Pk, A, B, C); Cp = W[:, :1] * A + W[:, 1:2] * B + W[:, 2:] * C; d2 = ((Pk - Cp) ** 2).sum(1).reshape(n, K); j = d2.argmin(1)
    t = cand[np.arange(n), j]; w = W.reshape(n, K, 3)[np.arange(n), j]; nt = np.cross(Xs[tri[t, 1]] - Xs[tri[t, 0]], Xs[tri[t, 2]] - Xs[tri[t, 0]])
    return dict(t=t, w=w, n=nt / np.linalg.norm(nt, axis=1, keepdims=True))


def pc_residual(Xs, tri, P, cor):
    """Point-to-plane residual e = n . (sum_k w_k x_k - p) with frozen correspondences."""
    c = (cor["w"][:, :, None] * Xs[tri[cor["t"]]]).sum(1); return ((c - P) * cor["n"]).sum(1)


def pc_seed(nn, tri, cor, e, sig):
    """dL/dx for L = sum e^2 / (2 sig^2) (all nodes, zero off the surface)."""
    g = np.zeros((nn, 3)); coef = (e / sig ** 2)[:, None] * cor["n"]
    for k in range(3):
        np.add.at(g, tri[cor["t"], k], cor["w"][:, k:k + 1] * coef)
    return g


def pc_gn_rows(par, tri, cor, sig):
    """Rows d e / d a (sparse): w_k (n . n_node) for the surface nodes of the corresponding triangle (deformation frozen)."""
    loc = -np.ones(par.nn, np.int64); loc[par.surf] = np.arange(par.ns); nodes = loc[tri[cor["t"]]]; r = np.repeat(np.arange(len(cor["t"])), 3)
    val = (cor["w"] * np.einsum("pi,pki->pk", cor["n"], par.N[nodes])).ravel() / sig
    return sp.coo_matrix((val, (r, nodes.ravel())), shape=(len(cor["t"]), par.ns)).tocsr()
