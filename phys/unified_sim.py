"""One simulator for pokes and drops: explicit tetrahedral FEM (Warp), same material law and relaxation as drop_sim (k_tets),
plus a kinematic stick (flat-ended cylinder) moving along the recorded tip path and a table/floor plane.

Contact     penalty per node, acceleration wc^2 * penetration along the exit direction, Coulomb friction as a velocity clamp
            (floor: friction mu_f; stick end face: friction mu_s, stick side wall: mu_side, relative to the stick velocity)
Stick       tip point p, axis u (unit, from the tip towards the holder), radius r, length L. A node inside is pushed out the short way:
            radially (penetration r - d) or down through the end face (penetration h).
Force       force on the stick = - sum over nodes of m * (velocity change from stick contact) / dt, averaged over each frame interval
Start       the body is placed in its fitted pose and settles under gravity (with mass-proportional damping) before frame 0
"""
import numpy as np
import warp as wp
import drop_sim as DS

wp.config.quiet = True


@wp.kernel
def k_nodes_u(x: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3d), f: wp.array(dtype=wp.vec3d), m: wp.array(dtype=wp.float64),
              dt: wp.float64, g: wp.vec3d, damp: wp.float64, kdrag: wp.float64, zf: wp.float64, wc2: wp.float64, mu_f: wp.float64,
              tip: wp.vec3d, ax: wp.vec3d, rad: wp.float64, length: wp.float64, vs: wp.vec3d, mu_s: wp.float64, mu_sd: wp.float64,
              fs: wp.array(dtype=wp.vec3d), en: wp.array(dtype=wp.float64)):
    i = wp.tid()
    vi = v[i]
    a = f[i] / m[i] + g - (kdrag * wp.length(vi)) * vi - damp * vi
    vn = vi + dt * a
    xi = x[i]
    pen = zf - xi[2]
    if pen > wp.float64(0.0):                                                                          # floor
        an = wc2 * pen
        vn = vn + wp.vec3d(wp.float64(0.0), wp.float64(0.0), dt * an)
        vt = wp.vec3d(vn[0], vn[1], wp.float64(0.0))
        s = wp.length(vt)
        if s > wp.float64(0.0):
            vn = vn - vt * (wp.min(mu_f * an * dt, s) / s)
        wp.atomic_add(en, 1, m[i] * an)
    q = xi - tip                                                                                       # stick
    h = wp.dot(q, ax)
    if h > wp.float64(0.0) and h < length:
        rv = q - h * ax
        d = wp.length(rv)
        if d < rad:
            pr = rad - d
            n = -ax
            pe = h
            mu_c = mu_s + wp.float64(0.0)
            if pr < h and d > wp.float64(1.0e-9):
                n = rv / d
                pe = pr
                mu_c = mu_sd
            an = wc2 * pe
            dv = n * (dt * an)
            vrel = vn + dv - vs
            vt = vrel - wp.dot(vrel, n) * n
            s = wp.length(vt)
            if s > wp.float64(0.0):
                dv = dv - vt * (wp.min(mu_c * an * dt, s) / s)
            vn = vn + dv
            wp.atomic_add(fs, 0, (-m[i] / dt) * dv)
    v[i] = vn
    x[i] = xi + dt * vn
    f[i] = wp.vec3d()
    wp.atomic_add(en, 2, wp.float64(0.5) * m[i] * wp.dot(vn, vn))


def surface_samples(V, tri, n=6000, seed=0):
    """Area-uniform points on the surface, as (triangle, barycentric weights), fixed on the rest mesh."""
    a, b, c = V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]]; ar = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed); t = rng.choice(len(tri), n, p=ar / ar.sum()); u = rng.random((n, 2)); m = u.sum(1) > 1; u[m] = 1 - u[m]
    return t, np.stack([1 - u[:, 0] - u[:, 1], u[:, 0], u[:, 1]], 1)


def at_samples(X, tri, smp):
    t, w = smp
    return w[:, :1] * X[tri[t, 0]] + w[:, 1:2] * X[tri[t, 1]] + w[:, 2:] * X[tri[t, 2]]


class UniSim(DS.DropSim):
    def run_poke(self, E, nu, terms, X0, tips, axes, rad=0.010, length=0.19, mu_s=0.5, mu_side=0.0, mu_f=0.3, fps=30.0, dt=None, wc=2.0e4, z_floor=0.0,
                 gravity=9.81, settle=0.3, settle_damp=30.0, damp=0.0, keep=None, skin_frac=0.0, anchors=None):
        """Body starts at node positions X0 (world, at rest pose), stick follows tips/axes (one row per frame). Frame 0 = after settling.
        Returns x (frames, keep, 3), F (frames, 3) force on the stick averaged over the interval ending at each frame, Ffloor, dt."""
        d = self.device; mu, lam = DS.lame(E, nu); lnh = lam + mu; alpha = 1.0 + mu / lnh
        dts = 0.4 * self.dt_stable(E, nu, skin_frac); dt = min(dt or dts, dts, 0.9 / wc)
        sub = int(np.ceil(1.0 / fps / dt)); dt = 1.0 / fps / sub
        terms = [(float(gg), float(t)) for gg, t in terms]; nt = len(terms)
        g_ = wp.array([t[0] for t in terms] or [0.0], dtype=wp.float64, device=d)
        dec = wp.array([np.exp(-dt / t[1]) for t in terms] or [0.0], dtype=wp.float64, device=d)
        cf = wp.array([(1.0 - np.exp(-dt / t[1])) / (dt / t[1]) for t in terms] or [0.0], dtype=wp.float64, device=d)
        ne = len(self.T)
        Sprev = wp.zeros(ne, dtype=wp.mat33d, device=d); hist = wp.zeros((ne, max(nt, 1)), dtype=wp.mat33d, device=d)
        mn = self.masses(skin_frac); wm = wp.array(mn, dtype=wp.float64, device=d)
        x = wp.array(np.asarray(X0, float), dtype=wp.vec3d, device=d); v = wp.zeros(len(self.V), dtype=wp.vec3d, device=d)
        f = wp.zeros(len(self.V), dtype=wp.vec3d, device=d); en = wp.zeros(4, dtype=wp.float64, device=d); fs = wp.zeros(1, dtype=wp.vec3d, device=d)
        gv = wp.vec3d(0.0, 0.0, -gravity); keep = np.arange(len(self.V)) if keep is None else np.asarray(keep)
        tips = np.asarray(tips, float); axes = np.asarray(axes, float); nf = len(tips)
        mu_ = wp.float64(mu); lnh_ = wp.float64(lnh); al_ = wp.float64(alpha); dt_ = wp.float64(dt); wc2 = wp.float64(wc * wc)

        def step(tp, ux, vel, dmp):
            wp.launch(DS.k_tets, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, mu_, lnh_, al_, nt, g_, dec, cf, Sprev, hist, f, en], device=d)
            wp.launch(k_nodes_u, dim=len(self.V), inputs=[x, v, f, wm, dt_, gv, wp.float64(dmp), wp.float64(0.0), wp.float64(z_floor), wc2, wp.float64(mu_f),
                                                         wp.vec3d(*tp), wp.vec3d(*ux), wp.float64(rad), wp.float64(length), wp.vec3d(*vel), wp.float64(mu_s), wp.float64(mu_side), fs, en], device=d)

        zero = (0.0, 0.0, 0.0)
        for _ in range(int(round(settle / dt))):
            step(tips[0], axes[0], zero, settle_damp)
        X = np.zeros((nf, len(keep), 3), np.float32); F = np.zeros((nf, 3)); Ff = np.zeros(nf)
        X[0] = x.numpy()[keep]
        for k in range(1, nf):
            fs.zero_(); en.zero_(); vel = (tips[k] - tips[k - 1]) * fps
            for s in range(sub):
                w = (s + 1) / sub; tp = (1 - w) * tips[k - 1] + w * tips[k]; ux = (1 - w) * axes[k - 1] + w * axes[k]; ux = ux / np.linalg.norm(ux)
                step(tp, ux, vel, damp)
            if anchors and k in anchors:
                self.anchor(x, v, *anchors[k], mn)
            X[k] = x.numpy()[keep]; F[k] = np.array(fs.numpy()[0]) / sub; Ff[k] = en.numpy()[1] / sub
        return dict(x=X, F=F, Ffloor=Ff, dt=dt, sub=sub)

    def anchor(self, x, v, Rt, pt, m):
        """Re-place the body rigidly in the plane of the table: rotate about the vertical through its centre to the target yaw and shift it
        horizontally to the target centre (data pose at the start of a poke). Deformation, tilt, height and stress history are kept."""
        X = x.numpy(); Vv = v.numpy(); c = (m[:, None] * X).sum(0) / m.sum(); A = ((X - c) * m[:, None]).T @ (self.V - (m[:, None] * self.V).sum(0) / m.sum())
        U, _, Vt = np.linalg.svd(A); Rs = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt; dR = np.asarray(Rt) @ Rs.T
        a = np.arctan2(dR[1, 0], dR[0, 0]); Rz = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
        Xn = (X - c) @ Rz.T + c; Xn[:, :2] += np.asarray(pt)[:2] - c[:2]
        x.assign(wp.array(Xn, dtype=wp.vec3d, device=self.device)); v.assign(wp.array(Vv @ Rz.T, dtype=wp.vec3d, device=self.device))
