"""UR5e kinematics (standard DH from Universal Robots), damped-least-squares IK for the rod pose,
and a simple capsule/cylinder visual model of the links."""
import numpy as np

DH_D = np.array([0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996])
DH_A = np.array([0.0, -0.425, -0.3922, 0.0, 0.0, 0.0])
DH_AL = np.array([np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0])
ROD_LEN, ROD_R = 0.192, 0.010
HOME = np.array([0.0, -1.9, 1.9, -1.57, -1.57, 0.0])


def dh(theta, d, a, al):
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(al), np.sin(al)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1.0]])


def fk(q, base=np.eye(4)):
    """returns list of 7 frames (base, after each joint) as 4x4"""
    T = [base.copy()]
    for i in range(6):
        T.append(T[-1] @ dh(q[i], DH_D[i], DH_A[i], DH_AL[i]))
    return T


def rod_pose(q, base):
    """flange frame; rod axis = flange z; rod tip = flange + ROD_LEN * z"""
    Tf = fk(q, base)[-1]
    return Tf[:3, 3] + ROD_LEN * Tf[:3, 2], Tf[:3, 2], Tf


def _err(Tf, p_tip, z_dir, x_ref):
    tip = Tf[:3, 3] + ROD_LEN * Tf[:3, 2]
    e_p = p_tip - tip
    e_z = np.cross(Tf[:3, 2], z_dir)                       # align rod axis
    e_x = np.cross(Tf[:3, 0], x_ref) * 0.2 if x_ref is not None else np.zeros(3)  # weak roll preference
    return np.r_[e_p, e_z + e_x]


def ik(p_tip, z_dir, base, q0, x_ref=None, iters=200, tol=1e-6, lam=0.02):
    q = np.array(q0, float)
    for it in range(iters):
        Tf = fk(q, base)[-1]; e = _err(Tf, p_tip, z_dir, x_ref)
        if np.linalg.norm(e[:3]) < tol and np.linalg.norm(np.cross(Tf[:3, 2], z_dir)) < 1e-5:
            return q, True
        J = np.zeros((6, 6)); h = 1e-6
        for j in range(6):
            dq = q.copy(); dq[j] += h; J[:, j] = -(_err(fk(dq, base)[-1], p_tip, z_dir, x_ref) - e) / h
        dqs = np.linalg.solve(J.T @ J + lam ** 2 * np.eye(6), J.T @ e)
        q = q + np.clip(dqs, -0.2, 0.2)
    Tf = fk(q, base)[-1]
    ok = np.linalg.norm(_err(Tf, p_tip, z_dir, None)[:3]) < 1e-4 and np.linalg.norm(np.cross(Tf[:3, 2], z_dir)) < 1e-3
    return q, ok


# visual links: (radius, frame index a, frame index b) cylinders between joint-frame origins + housings
LINK_R = [0.060, 0.060, 0.054, 0.045, 0.045, 0.045]


def link_segments(q, base):
    """list of (p0, p1, radius) cylinders approximating the arm (world frame)"""
    T = fk(q, base); P = [t[:3, 3] for t in T]; segs = []
    segs.append((base[:3, 3], P[1], 0.075))                       # base column
    # shoulder offset: UR has a lateral offset between upper-arm and forearm axes; use the joint axis lines
    z1 = T[1][:3, 2]; segs.append((P[1] - 0.07 * z1, P[1] + 0.07 * z1, 0.06))   # shoulder housing
    segs.append((P[1], P[2], 0.055))                              # upper arm
    z2 = T[2][:3, 2]; segs.append((P[2] - 0.06 * z2, P[2] + 0.06 * z2, 0.05))  # elbow housing
    segs.append((P[2], P[3], 0.045))                              # forearm
    segs.append((P[3], P[4], 0.042)); segs.append((P[4], P[5], 0.042)); segs.append((P[5], P[6], 0.040))
    return [(a, b, r) for a, b, r in segs if np.linalg.norm(b - a) > 1e-4]


def seg_transform(p0, p1):
    """pose (pos, quat xyzw) of a z-axis cylinder spanning p0->p1, and its half height"""
    c = (p0 + p1) / 2; d = p1 - p0; L = np.linalg.norm(d); z = d / L
    a = np.cross([0, 0, 1.0], z); s = np.linalg.norm(a); cth = z[2]
    if s < 1e-9:
        q = np.array([0, 0, 0, 1.0]) if cth > 0 else np.array([1.0, 0, 0, 0])
    else:
        ang = np.arctan2(s, cth); a = a / s; q = np.r_[a * np.sin(ang / 2), np.cos(ang / 2)]
    return c, q, L / 2


def base_for_approach(contact, d, standoff, rng, vertical=False, table_z=0.0):
    """choose a base pose so that the arm sits behind the tool. d: rod direction (unit, into the object)."""
    if vertical:
        az = rng.uniform(0, 2 * np.pi); r = rng.uniform(0.55, 0.65)   # outside the camera ring
        p = np.array([contact[0] + r * np.cos(az), contact[1] + r * np.sin(az), table_z])
    else:
        dh_ = np.array([d[0], d[1], 0.0]); dh_ /= np.linalg.norm(dh_)
        side = np.cross([0, 0, 1.0], dh_)
        p = contact - dh_ * (ROD_LEN + standoff + 0.40) + side * rng.uniform(-0.08, 0.08); p[2] = table_z
    yaw = np.arctan2(contact[1] - p[1], contact[0] - p[0])
    B = np.eye(4); c, s = np.cos(yaw), np.sin(yaw); B[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; B[:3, 3] = p
    return B


def seed_for(contact, d, B):
    """a reasonable elbow-up seed: joint 1 faces the target"""
    loc = np.linalg.inv(B) @ np.r_[contact, 1.0]
    q = HOME.copy(); q[0] = np.arctan2(loc[1], loc[0]); return q


def ik_multi(p_tip, z_dir, base, seeds, rng, n_random=24, avoid=None):
    """try given seeds then random ones; return the converged solution with the most 'natural' posture
    avoid(q)->penalty (e.g. links too close to the object / below the table)"""
    best = None
    cand = list(seeds) + [np.r_[rng.uniform(-np.pi, np.pi), rng.uniform(-2.8, -0.3), rng.uniform(0.3, 2.8),
                                rng.uniform(-np.pi, np.pi), rng.uniform(-np.pi, np.pi), 0.0] for _ in range(n_random)]
    for s in cand:
        q, ok = ik(p_tip, z_dir, base, s)
        if not ok:
            continue
        q = (q + np.pi) % (2 * np.pi) - np.pi
        pen = 0.0 if avoid is None else avoid(q)
        score = pen + 0.01 * np.sum((q - HOME) ** 2)
        if best is None or score < best[0]:
            best = (score, q, pen)
    return (None, None) if best is None else (best[1], best[2])


def seg_point_dist(p0, p1, X):
    d = p1 - p0; t = np.clip(((X - p0) @ d) / max(d @ d, 1e-12), 0, 1)
    return np.linalg.norm(X - (p0[None] + t[:, None] * d[None]), axis=1)


def arm_clearance(q, base, obj_pts, table_z=0.0):
    """min distance from arm links (excluding the rod) to object points minus link radius; and min link z"""
    segs = link_segments(q, base); dmin = np.inf; zmin = np.inf
    for a, b, r in segs[1:]:
        dmin = min(dmin, seg_point_dist(a, b, obj_pts).min() - r)
        zmin = min(zmin, min(a[2], b[2]) - r)
    return dmin, zmin
