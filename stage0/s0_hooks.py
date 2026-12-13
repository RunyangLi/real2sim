"""Read-only recording hooks for stage 0. Copies of the production node kernels (unified_sim.k_nodes_u, drop_sim.k_nodes) in which every
physics statement is kept verbatim; the only additions are writes to a separate record array. The tet kernel (drop_sim.k_tets) is used
unchanged. The drivers below copy the production drivers (UniSim.run_poke, DropSim.run) line for line and only add the record arrays,
the per-frame anchor amounts and an optional explicit step.
"""
import numpy as np
import warp as wp
import drop_sim as DS
import unified_sim as US

wp.config.quiet = True
NREC_P = 6      # poke, per frame: max stick penetration, max floor penetration, stick contact node-steps, side contact node-steps, floor contact node-steps, stick friction impulse |J_t|
NREC_D = 17     # drop, per substep: Jn, Jt(x,y), sum x*Jn, y*Jn, z*Jn, sum (x cross Jt) xyz, sum m x xyz, n contact, n stuck, sum m*slip, sum m (contact), max penetration


@wp.kernel
def k_nodes_u_rec(x: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3d), f: wp.array(dtype=wp.vec3d), m: wp.array(dtype=wp.float64),
                  dt: wp.float64, g: wp.vec3d, damp: wp.float64, kdrag: wp.float64, zf: wp.float64, wc2: wp.float64, mu_f: wp.float64,
                  tip: wp.vec3d, ax: wp.vec3d, rad: wp.float64, length: wp.float64, vs: wp.vec3d, mu_s: wp.float64, mu_sd: wp.float64,
                  fs: wp.array(dtype=wp.vec3d), en: wp.array(dtype=wp.float64), rec: wp.array2d(dtype=wp.float64), kf: int):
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
        wp.atomic_max(rec, kf, 1, pen)                                                                 # record
        wp.atomic_add(rec, kf, 4, wp.float64(1.0))                                                     # record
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
            side = wp.float64(0.0)                                                                     # record
            if pr < h and d > wp.float64(1.0e-9):
                n = rv / d
                pe = pr
                mu_c = mu_sd
                side = wp.float64(1.0)                                                                 # record
            an = wc2 * pe
            dv = n * (dt * an)
            vrel = vn + dv - vs
            vt = vrel - wp.dot(vrel, n) * n
            s = wp.length(vt)
            if s > wp.float64(0.0):
                dv = dv - vt * (wp.min(mu_c * an * dt, s) / s)
                wp.atomic_add(rec, kf, 5, m[i] * wp.min(mu_c * an * dt, s))                           # record
            vn = vn + dv
            wp.atomic_add(fs, 0, (-m[i] / dt) * dv)
            wp.atomic_max(rec, kf, 0, pe)                                                              # record
            wp.atomic_add(rec, kf, 2, wp.float64(1.0))                                                 # record
            wp.atomic_add(rec, kf, 3, side)                                                            # record
    v[i] = vn
    x[i] = xi + dt * vn
    f[i] = wp.vec3d()
    wp.atomic_add(en, 2, wp.float64(0.5) * m[i] * wp.dot(vn, vn))


@wp.kernel
def k_nodes_rec(x: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3d), f: wp.array(dtype=wp.vec3d), m: wp.array(dtype=wp.float64),
                dt: wp.float64, g_eff: wp.float64, kdrag: wp.float64, zf: wp.float64, wc2: wp.float64, mu_f: wp.float64, en: wp.array(dtype=wp.float64),
                rec: wp.array2d(dtype=wp.float64), st: int):
    i = wp.tid()
    vi = v[i]
    a = f[i] / m[i] + wp.vec3d(wp.float64(0.0), wp.float64(0.0), -g_eff) - (kdrag * wp.length(vi)) * vi
    vn = vi + dt * a
    xr = x[i]                                                                                          # record (position before the update)
    wp.atomic_add(rec, st, 9, m[i] * xr[0]); wp.atomic_add(rec, st, 10, m[i] * xr[1]); wp.atomic_add(rec, st, 11, m[i] * xr[2])
    pen = zf - x[i][2]
    if pen > wp.float64(0.0):
        an = wc2 * pen
        vn = vn + wp.vec3d(wp.float64(0.0), wp.float64(0.0), dt * an)
        vt = wp.vec3d(vn[0], vn[1], wp.float64(0.0))
        s = wp.length(vt)
        jn = m[i] * an * dt                                                                            # record
        jt = wp.vec3d()                                                                                # record
        slip = s                                                                                       # record
        if s > wp.float64(0.0):
            vn = vn - vt * (wp.min(mu_f * an * dt, s) / s)
            jt = -(m[i] * (wp.min(mu_f * an * dt, s) / s)) * vt                                       # record
            slip = s - wp.min(mu_f * an * dt, s)                                                       # record
        wp.atomic_add(en, 1, m[i] * an)                                                               # total normal contact force
        wp.atomic_add(en, 3, wp.float64(0.5) * m[i] * wc2 * pen * pen)                                # penalty energy
        lt = wp.cross(xr, jt)                                                                          # record
        wp.atomic_add(rec, st, 0, jn); wp.atomic_add(rec, st, 1, jt[0]); wp.atomic_add(rec, st, 2, jt[1])
        wp.atomic_add(rec, st, 3, xr[0] * jn); wp.atomic_add(rec, st, 4, xr[1] * jn); wp.atomic_add(rec, st, 5, xr[2] * jn)
        wp.atomic_add(rec, st, 6, lt[0]); wp.atomic_add(rec, st, 7, lt[1]); wp.atomic_add(rec, st, 8, lt[2])
        wp.atomic_add(rec, st, 12, wp.float64(1.0))
        if slip <= wp.float64(0.0):
            wp.atomic_add(rec, st, 13, wp.float64(1.0))
        wp.atomic_add(rec, st, 14, m[i] * slip); wp.atomic_add(rec, st, 15, m[i]); wp.atomic_max(rec, st, 16, pen)
    v[i] = vn
    x[i] = x[i] + dt * vn
    f[i] = wp.vec3d()
    wp.atomic_add(en, 2, wp.float64(0.5) * m[i] * wp.dot(vn, vn))                                     # kinetic energy


def anchor_rec(self, x, v, Rt, pt, m):
    """UniSim.anchor, verbatim, returning the applied yaw (deg) and horizontal shift (m)."""
    X = x.numpy(); Vv = v.numpy(); c = (m[:, None] * X).sum(0) / m.sum(); A = ((X - c) * m[:, None]).T @ (self.V - (m[:, None] * self.V).sum(0) / m.sum())
    U, _, Vt = np.linalg.svd(A); Rs = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt; dR = np.asarray(Rt) @ Rs.T
    a = np.arctan2(dR[1, 0], dR[0, 0]); Rz = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    Xn = (X - c) @ Rz.T + c; Xn[:, :2] += np.asarray(pt)[:2] - c[:2]
    x.assign(wp.array(Xn, dtype=wp.vec3d, device=self.device)); v.assign(wp.array(Vv @ Rz.T, dtype=wp.vec3d, device=self.device))
    return float(np.degrees(a)), (np.asarray(pt)[:2] - c[:2]).tolist()


def run_poke_rec(self, E, nu, terms, X0, tips, axes, rad=0.010, length=0.19, mu_s=0.5, mu_side=0.0, mu_f=0.3, fps=30.0, dt=None, wc=2.0e4, z_floor=0.0,
                 gravity=9.81, settle=0.3, settle_damp=30.0, damp=0.0, keep=None, skin_frac=0.0, anchors=None, hooked=True):
    """UniSim.run_poke line for line; hooked=False launches the production kernel (for the identity check)."""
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
    rec = wp.zeros((nf, NREC_P), dtype=wp.float64, device=d); kfr = [0]

    def step(tp, ux, vel, dmp):
        wp.launch(DS.k_tets, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, mu_, lnh_, al_, nt, g_, dec, cf, Sprev, hist, f, en], device=d)
        args = [x, v, f, wm, dt_, gv, wp.float64(dmp), wp.float64(0.0), wp.float64(z_floor), wc2, wp.float64(mu_f),
                wp.vec3d(*tp), wp.vec3d(*ux), wp.float64(rad), wp.float64(length), wp.vec3d(*vel), wp.float64(mu_s), wp.float64(mu_side), fs, en]
        if hooked:
            wp.launch(k_nodes_u_rec, dim=len(self.V), inputs=args + [rec, kfr[0]], device=d)
        else:
            wp.launch(US.k_nodes_u, dim=len(self.V), inputs=args, device=d)

    zero = (0.0, 0.0, 0.0)
    for _ in range(int(round(settle / dt))):
        step(tips[0], axes[0], zero, settle_damp)
    X = np.zeros((nf, len(keep), 3), np.float32); F = np.zeros((nf, 3)); Ff = np.zeros(nf); anc = {}
    X[0] = x.numpy()[keep]
    for k in range(1, nf):
        fs.zero_(); en.zero_(); vel = (tips[k] - tips[k - 1]) * fps; kfr[0] = k
        for s in range(sub):
            w = (s + 1) / sub; tp = (1 - w) * tips[k - 1] + w * tips[k]; ux = (1 - w) * axes[k - 1] + w * axes[k]; ux = ux / np.linalg.norm(ux)
            step(tp, ux, vel, damp)
        if anchors and k in anchors:
            anc[k] = anchor_rec(self, x, v, *anchors[k], mn)
        X[k] = x.numpy()[keep]; F[k] = np.array(fs.numpy()[0]) / sub; Ff[k] = en.numpy()[1] / sub
    R = rec.numpy(); R[:, 2:5] /= sub
    return dict(x=X, F=F, Ffloor=Ff, dt=dt, sub=sub, rec=R, anchors=anc)


def run_drop_rec(self, E, nu, terms, mu_f, c0, R0, v0, w0, n_frames, z_floor=0.0, g_eff=9.81, kdrag=0.0, fps=60.0, dt=2.5e-5, wc=2.0e4, diag=20,
                 keep=None, skin_frac=0.0, hooked=True):
    """DropSim.run line for line, with per-substep contact records (hooked=False: production kernel)."""
    d = self.device; mu, lam = DS.lame(E, nu); lnh = lam + mu; alpha = 1.0 + mu / lnh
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
    rec = wp.zeros(((n_frames - 1) * sub, NREC_D), dtype=wp.float64, device=d)
    step = 0
    for k in range(1, n_frames):
        for _ in range(sub):
            r_ = step % diag == 0
            if r_:
                en.zero_()
            wp.launch(DS.k_tets, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, mu, lnh, alpha, nt, g, dec, cf, Sprev, hist, f, en], device=d)
            if hooked:
                wp.launch(k_nodes_rec, dim=len(self.V), inputs=[x, v, f, wm, dt, g_eff, kdrag, z_floor, wc * wc, mu_f, en, rec, step], device=d)
            else:
                wp.launch(DS.k_nodes, dim=len(self.V), inputs=[x, v, f, wm, dt, g_eff, kdrag, z_floor, wc * wc, mu_f, en], device=d)
            if r_:
                e = en.numpy(); D.append((step * dt, e[0], e[2], e[3], e[1]))
            step += 1
        X[k] = x.numpy()[keep]
    D = np.array(D)
    return dict(x=X, t=D[:, 0], e_el=D[:, 1], e_kin=D[:, 2], e_pen=D[:, 3], fn=D[:, 4], dt=dt, sub=sub, rec=rec.numpy(), M=float(mn.sum()))
