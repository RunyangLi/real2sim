"""vbd0 geometry tools: copy of agent0/a0_geom.py with the shape levels changed (1 scales, 2 cage of 14 handles, 3 the 4x4x4 lattice).\nOriginal header: agent0 geometry tools (CPU, numpy/scipy only; no simulation, no truth).
Mesh surface distance, rigid pose per frame, shape parameterisation (level 1: three axis scales; level 2: + 4x4x4 free-form lattice with a
smoothness penalty), joint fit (one shape for all frames, one pose per frame, alternating, Huber), held-out patch residuals, frame-block bootstrap."""
import numpy as np
from scipy.spatial import cKDTree

HUB = 1.345


def tri_normals(X, tri):
    n = np.cross(X[tri[:, 1]] - X[tri[:, 0]], X[tri[:, 2]] - X[tri[:, 0]]); a = np.linalg.norm(n, axis=1); return n / np.maximum(a, 1e-30)[:, None], 0.5 * a


class Surf:
    """Closest point on a closed triangle surface: nearest surface vertex (k-d tree), then the triangles around it and around its neighbours."""

    def __init__(self, X, tri):
        self.X = np.asarray(X, float); self.tri = np.asarray(tri); self.sv = np.unique(self.tri); self.tree = cKDTree(self.X[self.sv])
        self.N, self.A = tri_normals(self.X, self.tri); inc = [[] for _ in range(len(self.X))]
        for t, (a, b, c) in enumerate(self.tri):
            inc[a].append(t); inc[b].append(t); inc[c].append(t)
        ring = []
        for v in self.sv:
            s = set(inc[v])
            for t in inc[v]:
                for u in self.tri[t]:
                    s.update(inc[u])
            ring.append(sorted(s))
        K = max(len(r) for r in ring); self.ring = np.array([r + [r[0]] * (K - len(r)) for r in ring])

    def update(self, X):
        """Same topology, new node positions (deformed surface of another frame)."""
        self.X = np.asarray(X, float); self.tree = cKDTree(self.X[self.sv]); self.N, self.A = tri_normals(self.X, self.tri); return self

    def closest(self, P):
        """-> signed distance d (outside positive), triangle index, barycentric weights (n, 3), unit direction n (d = n . (p - c))."""
        P = np.asarray(P, float); _, iv = self.tree.query(P); T = self.ring[iv]; n, K = T.shape
        A = self.X[self.tri[T, 0]]; B = self.X[self.tri[T, 1]]; C = self.X[self.tri[T, 2]]; Pk = np.broadcast_to(P[:, None, :], A.shape)
        W = _bary_closest(Pk.reshape(-1, 3), A.reshape(-1, 3), B.reshape(-1, 3), C.reshape(-1, 3)).reshape(n, K, 3)
        Cp = W[..., 0:1] * A + W[..., 1:2] * B + W[..., 2:3] * C; d2 = ((Pk - Cp) ** 2).sum(-1); j = d2.argmin(1); r = np.arange(n)
        t = T[r, j]; w = W[r, j]; c = Cp[r, j]; v = P - c; dist = np.sqrt(d2[r, j]); sg = np.sign((v * self.N[t]).sum(1)); sg[sg == 0] = 1.0
        nn = np.where(dist[:, None] > 1e-9, v / np.maximum(dist, 1e-30)[:, None] * sg[:, None], self.N[t]); return sg * dist, t, w, nn


def _bary_closest(p, a, b, c):
    """Barycentric coordinates of the closest point of triangle (a, b, c) to p (Ericson, vectorised)."""
    ab = b - a; ac = c - a; ap = p - a; d1 = (ab * ap).sum(1); d2 = (ac * ap).sum(1); bp = p - b; d3 = (ab * bp).sum(1); d4 = (ac * bp).sum(1)
    cp = p - c; d5 = (ab * cp).sum(1); d6 = (ac * cp).sum(1); vc = d1 * d4 - d3 * d2; vb = d5 * d2 - d1 * d6; va = d3 * d6 - d5 * d4
    den = va + vb + vc; den = np.where(np.abs(den) < 1e-30, 1e-30, den); v = vb / den; w = vc / den; W = np.stack([1 - v - w, v, w], 1)
    def setw(mask, vals):
        W[mask] = vals[mask]
    z = np.zeros_like(d1); o = np.ones_like(d1)
    t = d1 / np.where(np.abs(d1 - d3) < 1e-30, 1e-30, d1 - d3); setw((vc <= 0) & (d1 >= 0) & (d3 <= 0), np.stack([1 - t, t, z], 1))
    t = d2 / np.where(np.abs(d2 - d6) < 1e-30, 1e-30, d2 - d6); setw((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.stack([1 - t, z, t], 1))
    e = (d4 - d3) + (d5 - d6); t = (d4 - d3) / np.where(np.abs(e) < 1e-30, 1e-30, e); setw((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), np.stack([z, 1 - t, t], 1))
    setw((d1 <= 0) & (d2 <= 0), np.stack([o, z, z], 1)); setw((d3 >= 0) & (d4 <= d3), np.stack([z, o, z], 1)); setw((d6 >= 0) & (d5 <= d6), np.stack([z, z, o], 1))
    return W


def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def huber_w(r):
    """IRLS weights of the Huber loss for residuals in units of sigma."""
    a = np.abs(r); return np.where(a <= HUB, 1.0, HUB / np.maximum(a, 1e-30))


def tetvol(V, T):
    X = V[T]; return np.linalg.det(np.transpose(X[:, 1:] - X[:, :1], (0, 2, 1))) / 6.0


class Shape:
    """Rest shape V(g) = c + s * (V0 - c) + B c_h; g = [log s (3), handle displacements (nb x 3)]. Interior nodes follow the same map.
    level 1: three axis scales. level 2: cage of 14 handles (8 box corners + 6 face centres; weights: trilinear plus face bubbles, see cage_weights).
    level 3: the 4x4x4 Bernstein lattice of agent0 (upper-bound reference only)."""

    def __init__(self, V0, T, tri, level=1, lam=1.0):
        self.V0 = np.asarray(V0, float); self.T = np.asarray(T); self.tri = np.asarray(tri); self.c = 0.5 * (self.V0.min(0) + self.V0.max(0))
        lo, hi = self.V0.min(0) - 1e-6, self.V0.max(0) + 1e-6; u = (self.V0 - lo) / (hi - lo); self.u = u; b = lambda t: np.stack([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3], 1)
        self.B3 = np.einsum("ni,nj,nk->nijk", b(u[:, 0]), b(u[:, 1]), b(u[:, 2])).reshape(len(self.V0), 64); self.B2, self.hpos, edges = cage_weights(u); self.hpos = lo + self.hpos * (hi - lo)
        I = np.arange(64).reshape(4, 4, 4); rows = []
        for ax in range(3):                                                                                  # lattice: second differences along each lattice axis
            Im = np.moveaxis(I, ax, 0)
            for k in range(1, 3):
                for a, m, c_ in zip(Im[k - 1].ravel(), Im[k].ravel(), Im[k + 1].ravel()):
                    r = np.zeros(64); r[a] = 1; r[m] = -2; r[c_] = 1; rows.append(r)
            for k in range(3):                                                                               # first differences (keeps the lattice from drifting)
                for a, m in zip(Im[k].ravel(), Im[k + 1].ravel()):
                    r = np.zeros(64); r[a] = -0.3; r[m] = 0.3; rows.append(r)
        self.L3 = np.array(rows); rows = []
        for a, m in edges:                                                                                   # cage: displacement differences along the 36 cage edges
            r = np.zeros(14); r[a] = -1; r[m] = 1; rows.append(r)
        self.L2 = np.r_[np.array(rows), 0.3 * np.eye(14)]                                                    # plus a weak term on every handle (gauge against the per-frame poses)
        self.ls = np.zeros(3); self.lam = lam; self.level = 0; self.set_level(level)

    def set_level(self, level):
        """Switch the level, keeping the current shape: 2 -> 3 converts the cage displacement field to lattice control points (exact: the cage space is inside the lattice space)."""
        old = self.B @ self.cf if self.level >= 2 else None; self.level = level
        if level >= 2:
            self.B = self.B2 if level == 2 else self.B3; self.L = self.L2 if level == 2 else self.L3; nb = self.B.shape[1]; self.cf = np.zeros((nb, 3)); self.regw = np.ones(nb)
            if old is not None:
                self.cf = np.linalg.lstsq(self.B, old, rcond=None)[0]
        else:
            self.B = np.zeros((len(self.V0), 0)); self.L = np.zeros((0, 0)); self.cf = np.zeros((0, 3)); self.regw = np.ones(0)

    def nodes(self, ls=None, cf=None):
        ls = self.ls if ls is None else ls; cf = self.cf if cf is None else cf; V = self.c + np.exp(ls) * (self.V0 - self.c); return V + self.B @ cf if self.level >= 2 else V

    def npar(self):
        return 3 + 3 * self.B.shape[1]

    def get(self):
        return np.r_[self.ls, self.cf.ravel()]

    def set(self, g):
        self.ls = np.array(g[:3], float); self.cf = np.array(g[3:], float).reshape(-1, 3)

    def basis_rows(self, t, w, n):
        """Rows of d(n . x_closest)/dg for points with closest triangle t, barycentric w, direction n (linearised at the current g)."""
        tr = self.tri[t]; xs = (w[:, :, None] * (np.exp(self.ls) * (self.V0[tr] - self.c))).sum(1); A = n * xs                # d/d log s
        if self.level >= 2:
            Bp = (w[:, :, None] * self.B[tr]).sum(1); A = np.c_[A, (Bp[:, :, None] * n[:, None, :]).reshape(len(t), -1)]
        return A

    def reg_rows(self, sig):
        """Smoothness rows of the handle displacements (levels 2, 3), in units of sig; one block per coordinate."""
        if self.level < 2:
            return np.zeros((0, self.npar())), np.zeros(0)
        Lw = self.L * np.sqrt(self.lam) / sig; Lw = Lw * np.sqrt(np.maximum(self.regw, 1e-6))[None, :]; R = np.zeros((3 * len(Lw), self.npar()))
        for a in range(3):
            R[a * len(Lw):(a + 1) * len(Lw), 3 + a::3] = Lw
        return R, -R @ self.get()

    def inverted(self):
        return int((tetvol(self.nodes(), self.T) <= 0).sum())


def cage_weights(u):
    """Weights of the 14 cage handles at normalised box coordinates u (n, 3) in [0, 1]^3. Handles 0-7: corners (index 4 i + 2 j + k for corner (i, j, k));
    8-13: face centres x-, x+, y-, y+, z-, z+. Face handle: the face bubble, e.g. x+: u 4 v (1 - v) 4 w (1 - w); corner handle: trilinear weight minus a quarter of
    the bubbles of its three faces. The weights sum to 1 and reproduce every affine map of the handles exactly (a face centre is the mean of its four corners).
    -> weights (n, 14), handle positions in the unit box (14, 3), the 36 cage edges (12 box edges, 24 face centre to corner)."""
    x, y, z = u[:, 0], u[:, 1], u[:, 2]; lin = lambda t, b: t if b else 1 - t; bub = lambda t: 4 * t * (1 - t); W = np.zeros((len(u), 14)); pos = np.zeros((14, 3)); edges = []
    fb = [(1 - x) * bub(y) * bub(z), x * bub(y) * bub(z), (1 - y) * bub(x) * bub(z), y * bub(x) * bub(z), (1 - z) * bub(x) * bub(y), z * bub(x) * bub(y)]
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                c = 4 * i + 2 * j + k; pos[c] = (i, j, k); W[:, c] = lin(x, i) * lin(y, j) * lin(z, k) - 0.25 * (fb[i] + fb[2 + j] + fb[4 + k])
                for f in (i, 2 + j, 4 + k):
                    edges.append((8 + f, c))
                for ax, bit in ((0, i), (1, j), (2, k)):
                    if bit == 0:
                        edges.append((c, c + (4, 2, 1)[ax]))
    for f in range(6):
        W[:, 8 + f] = fb[f]; p = np.full(3, 0.5); p[f // 2] = f % 2; pos[8 + f] = p
    return W, pos, edges


def fit_pose(surf, P, R, t, sig, zf=None, wz=0.0, iters=8, extra=None):
    """Rigid pose (R, t), body -> world, minimising Huber(point-to-surface / sig). Optional support row: lowest node height = zf (sigma wz).
    extra: (points, sigma) of single surface points (contact onsets of this frame's poke are not used here). -> R, t, signed residuals (m)."""
    R = np.array(R, float); t = np.array(t, float)
    for _ in range(iters):
        Q = (P - t) @ R; d, tr, w, n = surf.closest(Q); r = d / sig; hw = np.sqrt(huber_w(r)); A = np.c_[-np.cross(Q, n), -n] / sig * hw[:, None]; b = -r * hw
        if zf is not None and wz > 0:
            Xw = surf.X[surf.sv] @ R.T + t; k = int(Xw[:, 2].argmin()); xb = surf.X[surf.sv][k]; ez = R[2]                                  # world z row in body coordinates
            A = np.r_[A, [np.r_[-np.cross(xb, ez), -ez] * (-1.0) / wz]]; b = np.r_[b, -(Xw[k, 2] - zf) / wz]
        dx = np.linalg.lstsq(A, b, rcond=None)[0]; dR = rodrigues(dx[:3]); t = t + R @ dx[3:]; R = R @ dR
        if np.abs(dx).max() < 1e-7:
            break
    Q = (P - t) @ R; d = surf.closest(Q)[0]; return R, t, d


def init_pose(surf, P):
    """Start pose from the point cloud: centroid and the nearest axis-aligned orientation is not assumed; identity rotation about the centroid offset."""
    return np.eye(3), P.mean(0) - surf.X[surf.sv].mean(0)


def make_patches(V0, tri, n=100, seed=0):
    """Fixed surface patches: k-means of the triangle centroids of the start mesh -> patch index per triangle, patch areas."""
    from scipy.cluster.vq import kmeans2
    c = V0[tri].mean(1); _, lab = kmeans2(c, n, minit="++", seed=seed); A = tri_normals(V0, tri)[1]; return lab, np.bincount(lab, A, n)


def _shape_jac_node(shape, b, e):
    """d(e . V_b)/dg for node b and direction e (3,)."""
    A = e * np.exp(shape.ls) * (shape.V0[b] - shape.c)
    if shape.level >= 2:
        A = np.r_[A, (shape.B[b][:, None] * e[None, :]).ravel()]
    return A


def fit_geometry(shape, frames, sig, zf=0.0, onsets=(), use_support=True, w_onset=1.0, sig_onset=0.0005, sig_support=0.00003, free=(), sig_free=0.0005,
                 n_outer=8, sub=1200, seed=0, log=None):
    """Joint Gauss-Newton fit of one shape and one pose per frame (pose blocks eliminated per frame), Huber weights, correspondences renewed every iteration.
    frames: list of dict(P (n,3) world points, R, t start pose); poses are updated in place. onsets: list of dict(p world point, f index into frames whose pose applies);
    free: same layout, points that must lie outside (used only when violated). Rows are in units of sigma: surface points sig, onsets sig_onset / sqrt(w_onset),
    support (lowest node on the table) sig_support. -> report dict; shape._lin keeps the per-frame normal-equation blocks for the bootstrap."""
    rng = np.random.default_rng(seed); sel = [rng.choice(len(f["P"]), min(sub, len(f["P"])), replace=False) for f in frames]; npar = shape.npar(); surf = Surf(shape.nodes(), shape.tri)
    for f in frames:
        f["R"], f["t"], _ = fit_pose(surf, f["P"], f["R"], f["t"], sig, zf if use_support else None, sig_support, iters=8)
    extra = {}
    for o in onsets:
        extra.setdefault(o["f"], []).append((o["p"], sig_onset / np.sqrt(w_onset), False))
    for o in free:
        extra.setdefault(o["f"], []).append((o["p"], sig_free, True))
    for it in range(n_outer):
        surf = Surf(shape.nodes(), shape.tri); blocks = []; ss = 0.0; nn_ = 0
        for fi, f in enumerate(frames):
            Q = (f["P"][sel[fi]] - f["t"]) @ f["R"]; d, tr, w, n = surf.closest(Q); Jg = [-shape.basis_rows(tr, w, n) / sig]; Jp = [np.c_[-np.cross(Q, n), -n] / sig]; r = [d / sig]; ss += float((d ** 2).sum()); nn_ += len(d)
            if use_support:
                Xw = surf.X[surf.sv] @ f["R"].T + f["t"]; k = int(Xw[:, 2].argmin()); bn = surf.sv[k]; xb = surf.X[bn]; ez = f["R"][2]
                Jg.append(_shape_jac_node(shape, bn, ez)[None, :] / sig_support); Jp.append(np.r_[np.cross(xb, ez), ez][None, :] / sig_support); r.append(np.array([(Xw[k, 2] - zf) / sig_support]))
            for p, s_, hinge in extra.get(fi, []):
                q = (p - f["t"]) @ f["R"]; d1, tr1, w1, n1 = surf.closest(q[None])
                if hinge and d1[0] >= 0:
                    continue
                Jg.append(-shape.basis_rows(tr1, w1, n1) / s_); Jp.append(np.c_[-np.cross(q[None], n1), -n1] / s_); r.append(d1 / s_)
            Jg = np.concatenate(Jg); Jp = np.concatenate(Jp); r = np.concatenate(r); hw = huber_w(r); Jgw = Jg * hw[:, None]; Jpw = Jp * hw[:, None]
            blocks.append(dict(Hgg=Jgw.T @ Jg, Hgp=Jgw.T @ Jp, Hpp=Jpw.T @ Jp + 1e-9 * np.eye(6), bg=-Jgw.T @ r, bp=-Jpw.T @ r))
        Rr, rr = shape.reg_rows(sig); Hreg = Rr.T @ Rr + 1e-6 * np.eye(npar); breg = Rr.T @ rr; dg, dps = _schur_solve(blocks, Hreg, breg, np.ones(len(frames))); g0 = shape.get(); step = 1.0
        while step > 1e-3:
            shape.set(g0 + step * dg)
            if shape.inverted() == 0:
                break
            step *= 0.5
        for f, dp in zip(frames, dps):
            f["t"] = f["t"] + f["R"] @ (step * dp[3:]); f["R"] = f["R"] @ rodrigues(step * dp[:3])
        if log:
            log(f"   geometry iter {it}: |dg| {np.abs(dg).max():.2e} step {step:.2f} point rms {1e3 * np.sqrt(ss / max(nn_, 1)):.3f} mm")
        if np.abs(step * dg).max() < 2e-5:
            break
    shape._lin = dict(blocks=blocks, Hreg=Hreg, breg=breg); return dict(iters=it + 1, inverted=shape.inverted(), step=step, vol=float(tetvol(shape.nodes(), shape.T).sum()))


def _schur_solve(blocks, Hreg, breg, wf):
    """Normal equations with the per-frame pose blocks eliminated; wf: weight (multiplicity) of every frame. -> dg, list of pose increments."""
    S = Hreg.copy(); b = breg.copy(); inv = []
    for B, w in zip(blocks, wf):
        if w == 0:
            inv.append(None); continue
        Hi = np.linalg.inv(B["Hpp"]); inv.append(Hi); S += w * (B["Hgg"] - B["Hgp"] @ Hi @ B["Hgp"].T); b += w * (B["bg"] - B["Hgp"] @ Hi @ B["bp"])
    dg = np.linalg.solve(S, b); return dg, [np.zeros(6) if Hi is None else Hi @ (B["bp"] - B["Hgp"].T @ dg) for B, Hi in zip(blocks, inv)]


def bootstrap(shape, nrep=20, block=5, seed=1):
    """Frame-block bootstrap of the shape at the final linearisation (correspondences fixed; poses re-solved with the shape).
    -> node std (m, norm over xyz) for all nodes, the first 3 principal node displacement fields (each scaled to one std), their stds in g."""
    L = shape._lin; rng = np.random.default_rng(seed); nf = len(L["blocks"]); nb = int(np.ceil(nf / block)); Gs = []
    for r in range(nrep):
        pick = rng.integers(0, nb, nb); wf = np.bincount(np.concatenate([np.arange(p * block, min((p + 1) * block, nf)) for p in pick]), minlength=nf).astype(float); Gs.append(_schur_solve(L["blocks"], L["Hreg"], L["breg"], wf)[0])
    Gs = np.array(Gs); Gs -= Gs.mean(0); g0 = shape.get(); V = shape.nodes(); D = []
    for dg in Gs:
        shape.set(g0 + dg); D.append(shape.nodes() - V)
    shape.set(g0); D = np.array(D); std = np.sqrt((D ** 2).sum(-1).mean(0) * nrep / (nrep - 1)); U, S, Vt = np.linalg.svd(Gs, full_matrices=False); S = S / np.sqrt(nrep - 1); modes = []
    for k in range(min(3, len(S))):
        shape.set(g0 + S[k] * Vt[k]); modes.append(shape.nodes() - V)
    shape.set(g0); return dict(node_std=std, modes=np.array(modes), mode_g=np.array([S[k] * Vt[k] for k in range(min(3, len(S)))]), sv=S[:3])


def patch_stats(shape, frames, lab, parea, sig, zf=0.0, use_support=True, min_pts=30):
    """Held-out frames: pose only (shape fixed), signed residuals binned by patch. -> per-patch mean (m), counts, observed mask, area fractions."""
    surf = Surf(shape.nodes(), shape.tri); n = len(parea); sm = np.zeros(n); cnt = np.zeros(n); allr = []
    for f in frames:
        R, t, d = fit_pose(surf, f["P"], f["R"], f["t"], sig, zf if use_support else None, 0.00003, iters=8); f["R"], f["t"] = R, t
        tr = surf.closest((f["P"] - t) @ R)[1]; sm += np.bincount(lab[tr], d, n); cnt += np.bincount(lab[tr], minlength=n); allr.append(d)
    obs = cnt >= min_pts; mean = np.where(obs, sm / np.maximum(cnt, 1), np.nan); a_obs = parea[obs].sum(); r = np.concatenate(allr)
    return dict(mean=mean, count=cnt, observed=obs, frac_within=float(parea[obs & (np.abs(mean) <= 0.0005)].sum() / a_obs), frac_over=float(parea[obs & (np.abs(mean) > 0.0005)].sum() / a_obs),
                rms=float(np.sqrt((r ** 2).mean())), mean_all=float(r.mean()), observed_area_frac=float(a_obs / parea.sum()))
