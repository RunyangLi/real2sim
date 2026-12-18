"""Interaction design: contact point selection, rod trajectories (pilot-controlled pokes), drops, arm placement."""
import numpy as np, trimesh
import ur_kin as U

PR = 0.001            # particle contact radius [m]
STANDOFF = 0.006      # rod tip start distance from the surface [m]
HOLD0, DWELL = 0.2, 0.2


class _Ray:
    """minimal ray caster (Moller-Trumbore over all triangles), API like trimesh's intersects_location"""
    def __init__(self, V, F):
        self.A = V[F[:, 0]]; self.e1 = V[F[:, 1]] - self.A; self.e2 = V[F[:, 2]] - self.A

    def intersects_location(self, origins, dirs, multiple_hits=False):
        locs, ri, ti = [], [], []
        for k, (o, d) in enumerate(zip(np.asarray(origins, float), np.asarray(dirs, float))):
            h = np.cross(d, self.e2); a = (self.e1 * h).sum(1); ok = np.abs(a) > 1e-14
            f = np.where(ok, 1 / np.where(ok, a, 1), 0); s = o - self.A; u = f * (s * h).sum(1)
            q = np.cross(s, self.e1); v = f * (q @ d); t = f * (self.e2 * q).sum(1)
            hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
            if hit.any():
                j = np.where(hit)[0][np.argmin(t[hit])]; locs.append(o + t[j] * d); ri.append(k); ti.append(j)
        return np.array(locs), np.array(ri, int), np.array(ti, int)


class _Mesh:
    def __init__(self, V, F):
        self.ray = _Ray(V, F); n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        self.face_normals = n / np.linalg.norm(n, axis=1, keepdims=True)


def surface_mesh(V, F):
    return _Mesh(np.asarray(V, float), np.asarray(F))


def pick_vertical(V, F, rng, tries=400):
    m = surface_mesh(V, F); lo, hi = V.min(0), V.max(0)
    for _ in range(tries):
        x, y = rng.uniform(lo[0], hi[0]), rng.uniform(lo[1], hi[1])
        loc, _, tri = m.ray.intersects_location([[x, y, hi[2] + 0.1]], [[0, 0, -1.0]], multiple_hits=False)
        if len(loc) == 0:
            continue
        n = m.face_normals[tri[0]]
        if n[2] < 0.4:
            continue
        # rod disc must rest on the surface: 8 rim rays must hit within 2.5 cm below the centre hit
        ok = True
        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            r = [x + U.ROD_R * np.cos(a), y + U.ROD_R * np.sin(a), hi[2] + 0.1]
            l2, _, _ = m.ray.intersects_location([r], [[0, 0, -1.0]], multiple_hits=False)
            if len(l2) == 0 or loc[0][2] - l2[0][2] > 0.025:
                ok = False; break
        if ok:
            return np.array(loc[0]), np.array([0, 0, -1.0])
    raise RuntimeError("no vertical contact point found")


def pick_horizontal(V, F, rng, az_range=(0, 2 * np.pi), exclude=None, tries=400):
    m = surface_mesh(V, F); lo, hi = V.min(0), V.max(0); c = (lo + hi) / 2; R = np.linalg.norm(hi - lo)
    H = hi[2] - lo[2]
    for _ in range(tries):
        az = rng.uniform(*az_range)
        if exclude is not None and exclude[0] <= az % (2 * np.pi) < exclude[1]:
            continue
        z = rng.uniform(lo[2] + max(0.15 * H, U.ROD_R + 0.006), lo[2] + 0.85 * H)
        d = -np.array([np.cos(az), np.sin(az), 0.0])
        lat = rng.uniform(-0.3, 0.3) * np.ptp(V[:, :2], 0).min()
        side = np.cross([0, 0, 1.0], d)
        o = np.array([c[0], c[1], z]) + side * lat - d * R
        loc, _, tri = m.ray.intersects_location([o], [d], multiple_hits=False)
        if len(loc) == 0:
            continue
        n = m.face_normals[tri[0]]
        if -(n @ d) < 0.5:
            continue
        ok = True; up = np.array([0, 0, 1.0])
        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            off = U.ROD_R * (np.cos(a) * side + np.sin(a) * up)
            l2, _, _ = m.ray.intersects_location([o + off], [d], multiple_hits=False)
            if len(l2) == 0 or (l2[0] - loc[0]) @ d > 0.025:
                ok = False; break
        if ok and loc[0][2] - lo[2] > U.ROD_R + 0.004:
            return np.array(loc[0]), d, float(az % (2 * np.pi))
    raise RuntimeError("no horizontal contact point found")


def rod_pose7(tip, d):
    """rod body pose: cylinder (z-axis) centred half a length behind the tip along -d"""
    c = tip - d * (U.ROD_LEN / 2); _, q, _ = U.seg_transform(tip - d * U.ROD_LEN, tip)
    return np.r_[c, q]


class PokeController:
    """per 120 Hz sample: advance at v until the axial force reaches the target or depth cap, then retract to standoff, dwell, next poke."""

    def __init__(self, contact, d, v, targets, depth_cap, t_max):
        self.c = contact; self.d = d; self.v = v; self.targets = list(targets); self.cap = depth_cap; self.t_max = t_max
        self.s0 = -(STANDOFF + PR)          # tip coordinate along d relative to the contact point (negative = outside)
        self.s = self.s0; self.vel = 0.0; self.phase = "hold"; self.t_phase = 0.0; self.k = 0; self.log = []

    def advance(self, t, dt, F_axial):
        """called after each force sample (time t = end of the sample just simulated, during which the rod moved
        at self.vel) with the measured axial force; updates s and returns the velocity for the next sample"""
        self.s = max(self.s0, self.s + self.vel * dt)
        if self.phase == "hold":
            if t + dt >= HOLD0 - 1e-9:
                self.phase = "in"
        elif self.phase == "in":
            if F_axial >= self.targets[self.k] or self.s >= self.cap:
                self.log.append(dict(poke=self.k, target=self.targets[self.k], t_turn=t, depth=self.s, force=F_axial, capped=bool(self.s >= self.cap)))
                self.phase = "out"
        elif self.phase == "out":
            if self.s <= self.s0 + 1e-9:
                self.s = self.s0; self.phase = "dwell"; self.t_phase = t; self.log[-1]["t_back"] = t
        elif self.phase == "dwell":
            if t - self.t_phase >= DWELL - 1e-9:
                self.k += 1
                self.phase = "in" if self.k < len(self.targets) else "done"
        self.vel = {"in": self.v, "out": -self.v}.get(self.phase, 0.0)
        return self.vel

    def tip(self, s):
        return self.c + self.d * s
