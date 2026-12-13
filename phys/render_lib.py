"""Small software renderer for the side-by-side videos: textured OBJ reading, camera projection, a surface skin carried by a
simulated surface, and painter's-algorithm rasterisation with OpenCV (2x supersampled)."""
import os, re, numpy as np, cv2
from scipy.spatial import cKDTree

P = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])       # dataset world (Y up) -> simulation (Z up)


def to_sim(Wm, y_floor):
    """Dataset world [m] -> simulation frame."""
    S = Wm @ P.T; S[:, 2] -= y_floor
    return S


def to_world(S, y_floor):
    """Simulation frame -> dataset world [m]."""
    S = np.array(S, float); S[..., 2] += y_floor
    return S @ P


def read_obj(path):
    """Vertices [mm], texture coordinates, faces (vertex and texture indices) and the texture image (RGB) of a textured OBJ."""
    V, VT, F, FT, mtl = [], [], [], [], None
    for line in open(path):
        if line.startswith("v "):
            V.append(line.split()[1:4])
        elif line.startswith("vt "):
            VT.append(line.split()[1:3])
        elif line.startswith("f "):
            t = [w.split("/") for w in line.split()[1:4]]
            F.append([int(a[0]) - 1 for a in t]); FT.append([int(a[1]) - 1 if len(a) > 1 and a[1] else -1 for a in t])
        elif line.startswith("mtllib"):
            mtl = line.split(None, 1)[1].strip()
    tex = None; d = os.path.dirname(path)
    if mtl and os.path.exists(os.path.join(d, mtl)):
        for line in open(os.path.join(d, mtl)):
            if line.strip().startswith("map_Kd"):
                p = os.path.join(d, line.split(None, 1)[1].strip())
                if os.path.exists(p):
                    tex = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    return np.array(V, float), np.array(VT, float), np.array(F, int), np.array(FT, int), tex


def face_colors(VT, FT, tex, default=(200, 60, 70)):
    """Colour of each face: the texture sampled at the centroid of its texture coordinates."""
    if tex is None or len(VT) == 0 or (FT < 0).any():
        return np.tile(np.array(default, float), (len(FT), 1))
    uv = VT[FT].mean(1); h, w = tex.shape[:2]
    x = np.clip(np.round(uv[:, 0] * (w - 1)), 0, w - 1).astype(int); y = np.clip(np.round((1.0 - uv[:, 1]) * (h - 1)), 0, h - 1).astype(int)
    return tex[y, x].astype(float)


# ------------------------------------------------------------------ skin carried by a simulated surface
def _closest(p, a, b, c):
    """Closest points on triangles (a, b, c) to points p, row by row (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.einsum("ij,ij->i", ab, ap); d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b; d3 = np.einsum("ij,ij->i", ab, bp); d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c; d5 = np.einsum("ij,ij->i", ab, cp); d6 = np.einsum("ij,ij->i", ac, cp)
    vc = d1 * d4 - d3 * d2; vb = d5 * d2 - d1 * d6; va = d3 * d6 - d5 * d4
    den = np.where(np.abs(va + vb + vc) > 1e-30, va + vb + vc, 1.0)
    q = a + ab * (vb / den)[:, None] + ac * (vc / den)[:, None]
    sel = lambda m, val: np.where(m[:, None], val, q)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_ab = np.nan_to_num(np.clip(d1 / (d1 - d3), 0, 1)); t_ac = np.nan_to_num(np.clip(d2 / (d2 - d6), 0, 1))
        t_bc = np.nan_to_num(np.clip((d4 - d3) / ((d4 - d3) + (d5 - d6)), 0, 1))
    q = sel((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), b + (c - b) * t_bc[:, None])
    q = sel((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * t_ac[:, None])
    q = sel((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * t_ab[:, None])
    q = sel((d6 >= 0) & (d5 <= d6), c); q = sel((d3 >= 0) & (d4 <= d3), b); q = sel((d1 <= 0) & (d2 <= 0), a)
    return q


def _normals(a, b, c):
    n = np.cross(b - a, c - a)
    return n / np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-12)


def embed(Pts, X, tri, k=8):
    """Attach points to the nearest triangle of the surface (X, tri): triangle, barycentric weights, offset along its normal."""
    a, b, c = X[tri[:, 0]], X[tri[:, 1]], X[tri[:, 2]]
    idx = cKDTree((a + b + c) / 3.0).query(Pts, k=k)[1]
    best = np.full(len(Pts), np.inf); T = np.zeros(len(Pts), int); Q = np.zeros_like(Pts)
    for j in range(k):
        t = idx[:, j]; q = _closest(Pts, a[t], b[t], c[t]); d = np.linalg.norm(Pts - q, axis=1); u = d < best
        best[u] = d[u]; T[u] = t[u]; Q[u] = q[u]
    A, B, C = a[T], b[T], c[T]; v0, v1, v2 = B - A, C - A, Q - A
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1); d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-30); wb = (d11 * d20 - d01 * d21) / den; wc = (d00 * d21 - d01 * d20) / den
    W = np.stack([1.0 - wb - wc, wb, wc], 1); off = ((Pts - Q) * _normals(A, B, C)).sum(1)
    return T, W, off, best


def carry(X, tri, T, W, off):
    """Positions of the attached points on the deformed surface X."""
    A, B, C = X[tri[T, 0]], X[tri[T, 1]], X[tri[T, 2]]
    return W[:, :1] * A + W[:, 1:2] * B + W[:, 2:] * C + off[:, None] * _normals(A, B, C)


# ------------------------------------------------------------------ cameras and drawing
class Camera:
    """OpenCV camera: world [m] -> camera by R, t; intrinsics K, distortion D; the image is the window (x0, y0, side) scaled to `size`."""

    def __init__(self, K, R, t, D=None, x0=0.0, y0=0.0, side=None, size=480, ss=2):
        self.K = np.asarray(K, float); self.R = np.asarray(R, float); self.t = np.asarray(t, float); self.D = None if D is None else np.asarray(D, float)
        self.x0, self.y0 = x0, y0; self.side = side or 2.0 * self.K[0, 2]; self.size = size; self.ss = ss
        self.rvec = cv2.Rodrigues(self.R)[0]

    def project(self, Wm):
        Pc = Wm @ self.R.T + self.t
        if self.D is None:
            uv = Pc[:, :2] / Pc[:, 2:3] * np.array([self.K[0, 0], self.K[1, 1]]) + self.K[:2, 2]
        else:
            uv = cv2.projectPoints(np.ascontiguousarray(Wm), self.rvec, self.t, self.K, self.D)[0].reshape(-1, 2)
        s = self.size * self.ss / self.side
        return (uv - np.array([self.x0, self.y0])) * s, Pc[:, 2], Pc

    @staticmethod
    def look_at(eye, target, f, cx, cy, up=(0.0, 1.0, 0.0)):
        eye, target, up = np.asarray(eye, float), np.asarray(target, float), np.asarray(up, float)
        z = target - eye; z /= np.linalg.norm(z); x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
        R = np.stack([x, y, z]); return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]), R, -R @ eye


def draw(img, cam, Wm, F, colors, light=(0.35, 1.0, 0.25), ambient=0.3):
    """Painter's algorithm: faces sorted far to near, flat two-sided shading by a light fixed in the world (Y up)."""
    uv, z, Pc = cam.project(Wm)
    n = np.cross(Wm[F[:, 1]] - Wm[F[:, 0]], Wm[F[:, 2]] - Wm[F[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-12)
    l = np.asarray(light, float); l /= np.linalg.norm(l)
    shade = ambient + (1.0 - ambient) * np.abs(n @ l)
    col = np.clip(colors * shade[:, None], 0, 255).astype(np.uint8)[:, ::-1]                      # RGB -> BGR for OpenCV
    zf = z[F].mean(1); ok = (z[F] > 0.05).all(1); order = np.argsort(-zf); order = order[ok[order]]
    pts = np.round(uv * 4).astype(np.int32)                                                         # 2 bits of sub-pixel precision
    for f in order:
        cv2.fillConvexPoly(img, pts[F[f]], col[f].tolist(), lineType=cv2.LINE_8, shift=2)
    return img


def cylinder(p0, u, r, length, n=16, m=10):
    """Closed cylinder from p0 along unit vector u, cut into m rings along its length (small faces sort well)."""
    u = np.asarray(u, float) / np.linalg.norm(u); a = np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0]); a /= np.linalg.norm(a); b = np.cross(u, a)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False); ring = (np.cos(th)[:, None] * a + np.sin(th)[:, None] * b) * r
    V = np.vstack([p0 + u * (length * k / m) + ring for k in range(m + 1)] + [p0[None], (p0 + u * length)[None]]); F = []
    c0, c1 = (m + 1) * n, (m + 1) * n + 1
    for k in range(m):
        for i in range(n):
            j = (i + 1) % n
            F += [(k * n + i, k * n + j, (k + 1) * n + j), (k * n + i, (k + 1) * n + j, (k + 1) * n + i)]
    for i in range(n):
        j = (i + 1) % n
        F += [(c0, j, i), (c1, m * n + i, m * n + j)]
    return V, np.array(F)


def checker(x0, x1, z0, z1, y, tile=0.1, c0=(214, 214, 208), c1=(190, 190, 184)):
    """Chequered floor at height y (world, Y up): vertices, faces and face colours."""
    xs = np.arange(np.floor(x0 / tile), np.ceil(x1 / tile)) * tile; zs = np.arange(np.floor(z0 / tile), np.ceil(z1 / tile)) * tile; V, F, C = [], [], []
    for i, x in enumerate(xs):
        for j, z in enumerate(zs):
            k = len(V); V += [(x, y, z), (x + tile, y, z), (x + tile, y, z + tile), (x, y, z + tile)]; F += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
            C += [c0 if (i + j) % 2 == 0 else c1] * 2
    return np.array(V, float), np.array(F), np.array(C, float)


def new_canvas(cam, bg=(236, 236, 236)):
    s = cam.size * cam.ss
    return np.full((s, s, 3), bg[::-1], np.uint8)


def finish(img, cam):
    return cv2.cvtColor(cv2.resize(img, (cam.size, cam.size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
