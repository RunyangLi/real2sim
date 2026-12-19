"""
Mesh + FFD geometry for the particle positions.

This file is an addition to MonoPhysics (it is not part of the original code).
It replaces "every particle position is a free variable" by

    lattice offsets dC  ->  mesh nodes  ->  particles

    node      X_n = X_n0 + W_n . dC                 W_n: Bernstein weights of the node on an n^3 lattice
    particle  x_p = sum_b w_pb X_{n(p,b)}           barycentric coordinates in a voxel tet mesh
            = x_p0 + (B . W_n) . dC = x_p0 + M . dC

so the particle positions are a linear function of the lattice offsets, and the
gradient with respect to dC is M^T times the gradient with respect to the
particles. Positions are kept as x_p0 + M . dC, so dC = 0 gives back the input
particles bit for bit.

The mesh is built once from the initial particles (camera frame, before the
global scale): a voxel grid with `nv` cells along the bounding-box diagonal (default 16),
every occupied cell split into 6 tetrahedra (Kuhn split).

The numerical core is NumPy only; `MeshFFD` is the thin torch wrapper used by
GaussianModel.
"""

from itertools import permutations
from math import comb

import numpy as np


# ----------------------------------------------------------------------------- mesh
def voxel_tet_mesh(P, h):
    """Particles P (N,3) -> occupied voxels of size h -> tet mesh.
    Every voxel that holds at least one particle is kept, so every particle lies inside the mesh.
    Returns dict(nodes (Nn,3), tets (Nt,4), lo, h, occ, nid)."""
    P = np.asarray(P, np.float64)
    lo = P.min(0) - 0.5 * h
    ijk = np.floor((P - lo) / h).astype(np.int64)
    shape = ijk.max(0) + 1
    occ = np.zeros(shape, bool)
    occ[tuple(ijk.T)] = True
    cells = np.argwhere(occ)
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    uniq = np.unique((cells[:, None, :] + corners[None]).reshape(-1, 3), axis=0)
    nid = -np.ones(shape + 1, np.int64)
    nid[tuple(uniq.T)] = np.arange(len(uniq))
    e = np.eye(3, dtype=np.int64)
    tets = []
    for perm in permutations(range(3)):  # Kuhn split: 6 tets around the cell diagonal, faces of neighbouring cells match
        v0 = cells
        v1 = v0 + e[perm[0]]
        v2 = v1 + e[perm[1]]
        v3 = v0 + 1
        t = np.stack([nid[tuple(v.T)] for v in (v0, v1, v2, v3)], 1)
        if np.linalg.det(np.stack([e[perm[0]], e[perm[0]] + e[perm[1]], np.ones(3)], 1)) < 0:
            t = t[:, [0, 1, 3, 2]]
        tets.append(t)
    return dict(nodes=lo + h * uniq, tets=np.concatenate(tets), lo=lo, h=float(h), occ=occ, nid=nid)


def embed(P, mesh):
    """Barycentric coordinates of the particles in the mesh: (idx (N,4) node ids, w (N,4) weights), P = sum_b w_b nodes[idx_b]."""
    lo, h, occ, nid = mesh["lo"], mesh["h"], mesh["occ"], mesh["nid"]
    g = (np.asarray(P, np.float64) - lo) / h
    c = np.clip(np.floor(g).astype(np.int64), 0, np.array(occ.shape) - 1)
    if not occ[tuple(c.T)].all():
        raise ValueError("a particle lies outside the mesh")
    u = np.clip(g - c, 0.0, 1.0)
    order = np.argsort(-u, axis=1)  # the Kuhn tet of a point is given by the order of its local coordinates
    us = np.take_along_axis(u, order, 1)
    w = np.stack([1 - us[:, 0], us[:, 0] - us[:, 1], us[:, 1] - us[:, 2], us[:, 2]], 1)
    e = np.eye(3, dtype=np.int64)
    v0 = c
    v1 = v0 + e[order[:, 0]]
    v2 = v1 + e[order[:, 1]]
    v3 = c + 1
    idx = np.stack([nid[tuple(v.T)] for v in (v0, v1, v2, v3)], 1)
    return idx, w


# ----------------------------------------------------------------------------- FFD lattice
def bernstein_W(X, lo, hi, n):
    """Trivariate Bernstein weights of points X on an n^3 lattice over the box [lo, hi]: (len(X), n^3), rows sum to 1."""
    U = np.clip((np.asarray(X, np.float64) - lo) / (hi - lo), 0, 1)
    B = [np.stack([comb(n - 1, i) * U[:, a] ** i * (1 - U[:, a]) ** (n - 1 - i) for i in range(n)], 1) for a in range(3)]
    return np.einsum("ni,nj,nk->nijk", B[0], B[1], B[2]).reshape(len(U), n**3)


def lattice_edges(n):
    idx = np.arange(n**3).reshape(n, n, n)
    return np.concatenate(
        [np.stack([np.take(idx, range(n - 1), axis=a).ravel(), np.take(idx, range(1, n), axis=a).ravel()], 1) for a in range(3)]
    )


def elevate(D, n0, n1):
    """Bernstein degree elevation: offsets on an n0^3 lattice -> the n1^3 lattice that gives exactly the same displacement field."""
    T = np.eye(n0)
    for p in range(n0 - 1, n1 - 1):
        E = np.zeros((p + 2, p + 1))
        for i in range(p + 2):
            if i > 0:
                E[i, i - 1] = i / (p + 1)
            if i < p + 1:
                E[i, i] = 1 - i / (p + 1)
        T = E @ T
    return np.einsum("ai,bj,ck,ijkd->abcd", T, T, T, np.asarray(D, np.float64).reshape(n0, n0, n0, 3)).reshape(n1**3, 3)


class MeshFFDCore:
    """NumPy core: mesh, embedding and the linear map M from lattice offsets to particle displacements."""

    def __init__(self, xyz0, nv=16, n=2):
        P = np.asarray(xyz0, np.float64)
        self.diag = float(np.linalg.norm(P.max(0) - P.min(0)))
        self.mesh = voxel_tet_mesh(P, self.diag / nv)
        self.nodes0 = self.mesh["nodes"]
        self.tets = self.mesh["tets"]
        self.idx, self.w = embed(P, self.mesh)
        self.lo, self.hi = self.nodes0.min(0), self.nodes0.max(0)  # lattice box = bounding box of the mesh nodes
        self.embed_err = float(np.abs((self.nodes0[self.idx] * self.w[..., None]).sum(1) - P).max())
        self.set_lattice(n)

    def set_lattice(self, n):
        self.n = int(n)
        self.Wn = bernstein_W(self.nodes0, self.lo, self.hi, self.n)  # (Nn, n^3)
        self.M = (self.Wn[self.idx] * self.w[..., None]).sum(1)  # (N, n^3) = B . Wn
        self.edges = lattice_edges(self.n)

    def displacement(self, dC):
        return self.M @ np.asarray(dC, np.float64)

    def nodes(self, dC):
        return self.nodes0 + self.Wn @ np.asarray(dC, np.float64)

    def pull_grad(self, g_xyz):
        return self.M.T @ np.asarray(g_xyz, np.float64)


# ----------------------------------------------------------------------------- torch wrapper
class MeshFFD:
    """Holds the lattice offsets dC (the only geometry variable besides the global scale) and maps them to particle positions."""

    def __init__(self, xyz0, nv=16, n=2, lam_s=0.0, lam_m=0.0):
        import torch

        self.torch = torch
        self.xyz0 = xyz0.detach().clone()
        self.core = MeshFFDCore(self.xyz0.double().cpu().numpy(), nv=nv, n=n)
        self.lam_s, self.lam_m = float(lam_s), float(lam_m)
        self.dC = torch.nn.Parameter(torch.zeros((n**3, 3), dtype=self.xyz0.dtype, device=self.xyz0.device))
        self._to_torch()

    def _to_torch(self):
        t = self.torch
        self.M = t.as_tensor(self.core.M, dtype=self.xyz0.dtype, device=self.xyz0.device)
        self.edges = t.as_tensor(self.core.edges, dtype=t.long, device=self.xyz0.device)

    @property
    def n(self):
        return self.core.n

    def positions(self):
        """Particle positions (same frame as the input): x0 + M . dC."""
        return self.xyz0 + self.M @ self.dC

    def grad_from_particles(self, g_xyz):
        """dL/d(dC) = M^T dL/dx, plus the optional lattice regularizer lam_s * sum_edges |dC_i - dC_j|^2 + lam_m * sum |dC|^2."""
        t = self.torch
        g = self.M.T @ t.nan_to_num(g_xyz, nan=0.0, posinf=0.0, neginf=0.0)
        if self.lam_s > 0:
            d = self.dC.detach()[self.edges[:, 0]] - self.dC.detach()[self.edges[:, 1]]
            g = g.index_add(0, self.edges[:, 0], 2 * self.lam_s * d).index_add(0, self.edges[:, 1], -2 * self.lam_s * d)
        if self.lam_m > 0:
            g = g + 2 * self.lam_m * self.dC.detach()
        return g

    def refine(self, n1):
        """Switch to a finer lattice without changing the current displacement field (exact degree elevation)."""
        t = self.torch
        dC1 = elevate(self.dC.detach().double().cpu().numpy(), self.core.n, n1)
        self.core.set_lattice(n1)
        self.dC = t.nn.Parameter(t.as_tensor(dC1, dtype=self.xyz0.dtype, device=self.xyz0.device))
        self._to_torch()

    def state(self):
        c = self.core
        dC = self.dC.detach().double().cpu().numpy()
        return dict(n=c.n, lo=c.lo, hi=c.hi, dC=dC, nodes0=c.nodes0, nodes=c.nodes(dC), tets=c.tets, idx=c.idx, w=c.w, h=c.mesh["h"], embed_err=c.embed_err)
