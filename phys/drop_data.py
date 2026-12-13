"""Dropping takes of PokeFlex: rigid pose per frame, free-flight model, impact summary.

Frames  mesh/world: millimetres, +Y up.  Simulation: metres, +Z up,  (x, y, z)_sim = (z, x, y - y_floor)_world.
Body    box with half sizes h and rounded edges of radius r (signed distance = box(h - r) - r).
Flight  d2p/dt2 = -g_eff e_z - k |v| v      (g_eff: gravity less buoyancy and added mass; k: quadratic air drag per unit mass)
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

P = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])      # world (Y up) -> sim (Z up)
FPS = 60.0


def load_drops(path, y_floor=0.278134):
    D = np.load(path); out = []
    for i in range(3):
        if "pts%d" % i not in D.files:
            break
        p = D["pts%d" % i].astype(float) * 0.05e-3 @ P.T; p[..., 2] -= y_floor
        S = D["sum%d" % i]
        out.append(dict(pts=p, nv=S[:, 0].astype(int), vol=S[:, 2] * 1e-9, zmin=S[:, 11] * 1e-3 - y_floor, zlow=S[:, 12] * 1e-3 - y_floor,
                        hash=D["hash%d" % i]))
    return out


def rbox_sdf(q, h, r):
    """Signed distance of points q (box frame) to a box of half sizes h with edges rounded by r."""
    a = np.abs(q) - (h - r)
    return np.linalg.norm(np.maximum(a, 0.0), axis=1) + np.minimum(a.max(1), 0.0) - r


def _res(x, pts, h, r, R0):
    R = R0 @ Rot.from_rotvec(x[:3]).as_matrix()
    return rbox_sdf((pts - x[3:6]) @ R, h, r)


def fit_pose(pts, h, r, R0, t0, f_scale=0.002):
    s = least_squares(_res, np.r_[0.0, 0.0, 0.0, t0], args=(pts, h, r, R0), loss="soft_l1", f_scale=f_scale)
    R = R0 @ Rot.from_rotvec(s.x[:3]).as_matrix()
    d = rbox_sdf((pts - s.x[3:6]) @ R, h, r)
    return R, s.x[3:6], float(np.sqrt(np.mean(d**2))), d


def init_pose(pts, h, r, n=3000, seed=0):
    t0 = 0.5 * (pts.min(0) + pts.max(0)); Rs = Rot.random(n, random_state=seed).as_matrix()
    cost = [np.mean(np.abs(rbox_sdf((pts - t0) @ R, h, r))) for R in Rs]
    best = None
    for k in np.argsort(cost)[:6]:
        f = fit_pose(pts, h, r, Rs[k], t0)
        if best is None or f[2] < best[2]:
            best = f
    return best


def track_poses(pts, h, r):
    """Pose of every frame, each started from the previous frame's pose (keeps one of the 24 equivalent cube frames)."""
    n = len(pts); R = np.zeros((n, 3, 3)); t = np.zeros((n, 3)); e = np.zeros(n)
    R[0], t[0], e[0], _ = init_pose(pts[0], h, r)
    for j in range(1, n):
        guess = t[j - 1] + (t[j - 1] - t[j - 2] if j > 1 else 0.0)
        R[j], t[j], e[j], _ = fit_pose(pts[j], h, r, R[j - 1], guess)
    return R, t, e


def low_point(R, t, h, r):
    """Height of the lowest point of the rounded box."""
    return t[..., 2] - (np.abs(R[..., 2, :]) * (h - r)).sum(-1) - r


def flight(p0, v0, g_eff, k, n, fps=FPS, sub=20):
    """Positions at n frames (frame 0 = p0) of a point mass with quadratic drag (RK4)."""
    dt = 1.0 / fps / sub; p = np.array(p0, float); v = np.array(v0, float); out = [p.copy()]; vel = [v.copy()]
    acc = lambda v: np.array([0.0, 0.0, -g_eff]) - k * np.linalg.norm(v) * v
    for _ in range(n - 1):
        for _ in range(sub):
            k1 = acc(v); k2 = acc(v + 0.5 * dt * k1); k3 = acc(v + 0.5 * dt * k2); k4 = acc(v + dt * k3)
            p = p + dt * v + dt * dt * (k1 + k2 + k3) / 6.0; v = v + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        out.append(p.copy()); vel.append(v.copy())
    return np.array(out), np.array(vel)


def fit_flights(segs, g_eff=None, k=None):
    """segs: list of (n, 3) centre tracks in free flight. Shared g_eff and k (fitted when None), per-segment start state."""
    x0 = []
    for c in segs:
        x0 += list(c[0]) + list((c[1] - c[0]) * FPS)
    free = [g_eff is None, k is None]; x0 += ([9.5] if free[0] else []) + ([0.02] if free[1] else [])

    def unpack(x):
        i = 6 * len(segs); g = x[i] if free[0] else g_eff; i += int(free[0]); kk = x[i] if free[1] else k
        return g, kk

    def res(x):
        g, kk = unpack(x); r = []
        for i, c in enumerate(segs):
            r.append((flight(x[6 * i : 6 * i + 3], x[6 * i + 3 : 6 * i + 6], g, kk, len(c))[0] - c).ravel())
        return np.concatenate(r)

    s = least_squares(res, np.array(x0), x_scale=np.r_[np.tile([0.01, 0.01, 0.01, 0.1, 0.1, 0.1], len(segs)), [0.1] * free[0], [0.01] * free[1]])
    g, kk = unpack(s.x); r = res(s.x)
    # standard errors of the shared parameters from the Jacobian
    J = s.jac; cov = np.linalg.pinv(J.T @ J) * (r @ r) / max(len(r) - len(s.x), 1); se = np.sqrt(np.diag(cov))[6 * len(segs):]
    return dict(g_eff=float(g), k=float(kk), se=se, states=s.x[: 6 * len(segs)].reshape(-1, 6), rms=float(np.sqrt(np.mean(r**2))))


def spin(R, fps=FPS):
    """World-frame angular velocity between consecutive frames [rad/s]."""
    return np.array([Rot.from_matrix(R[j + 1] @ R[j].T).as_rotvec() * fps for j in range(len(R) - 1)])
