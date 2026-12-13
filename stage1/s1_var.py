"""Stage 1 variant module. Production code (unified_sim.py, drop_sim.py) is imported and never changed; this module holds copies of the
production kernels and drivers with
  * read-only records (separate arrays; no physics statement changed), and
  * the stage 1 variant switches, which default to the production behaviour:
      rf     numerical fillet radius of the stick's end-face edge (0 = production flat-ended cylinder)
      wc     contact penalty rate (production 2e4 1/s); time step rule below
      gvec   gravity vector of the drop kernel (production (0, 0, -g_eff)); used only by the friction unit tests
Time step   dt = min(0.4 * stable step of the mesh, C / wc) with C = (0.4 * stable step of the production u9 mesh) * 2e4, so that wc * dt never
            exceeds the production value; with u9 and wc = 2e4 this is the production step exactly.
Fillet      the end-face edge is rounded with a quarter torus (tube radius rf, ring radius r - rf); a node in the corner zone is pushed out along
            the torus normal; it counts as end face (friction mu_s) when its normal is within 45 deg of the stick axis, else as side wall (mu_side).
"""
import numpy as np
import warp as wp
import drop_sim as DS
import unified_sim as US

wp.config.quiet = True
NREC_PS = 25    # poke, per substep: see k_nodes_pv
NREC_PF = 6     # poke, per frame: max stick pen, max floor pen, stick contacts, side contacts, floor contacts, torus contacts (counts / substep)
NREC_D = 28     # drop, per substep: see k_nodes_dv


@wp.kernel
def k_tets_rec(x: wp.array(dtype=wp.vec3d), tets: wp.array2d(dtype=wp.int32), Dmi: wp.array(dtype=wp.mat33d), vol: wp.array(dtype=wp.float64),
               mu: wp.float64, lnh: wp.float64, alpha: wp.float64, nterm: int, g: wp.array(dtype=wp.float64), dec: wp.array(dtype=wp.float64),
               cf: wp.array(dtype=wp.float64), Sprev: wp.array(dtype=wp.mat33d), hist: wp.array2d(dtype=wp.mat33d), f: wp.array(dtype=wp.vec3d),
               en: wp.array(dtype=wp.float64), jrun: wp.array(dtype=wp.float64), jstep: wp.array(dtype=wp.int32), jfr: wp.array(dtype=wp.float64), st: int):
    e = wp.tid()
    i = tets[e, 0]; j = tets[e, 1]; k = tets[e, 2]; l = tets[e, 3]
    x0 = x[i]
    F = wp.matrix_from_cols(x[j] - x0, x[k] - x0, x[l] - x0) * Dmi[e]
    f0 = wp.vec3d(F[0, 0], F[1, 0], F[2, 0]); f1 = wp.vec3d(F[0, 1], F[1, 1], F[2, 1]); f2 = wp.vec3d(F[0, 2], F[1, 2], F[2, 2])
    C = wp.matrix_from_cols(wp.cross(f1, f2), wp.cross(f2, f0), wp.cross(f0, f1))                     # cofactor matrix dJ/dF
    J = wp.dot(f0, wp.cross(f1, f2))
    if J < jrun[e]:                                                                                    # record
        jrun[e] = J                                                                                    # record
        jstep[e] = st                                                                                  # record
    if J < jfr[e]:                                                                                     # record
        jfr[e] = J                                                                                     # record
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
def k_nodes_pv(x: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3d), f: wp.array(dtype=wp.vec3d), m: wp.array(dtype=wp.float64),
               dt: wp.float64, g: wp.vec3d, damp: wp.float64, kdrag: wp.float64, zf: wp.float64, wc2: wp.float64, mu_f: wp.float64,
               tip: wp.vec3d, ax: wp.vec3d, rad: wp.float64, length: wp.float64, vs: wp.vec3d, mu_s: wp.float64, mu_sd: wp.float64,
               fs: wp.array(dtype=wp.vec3d), en: wp.array(dtype=wp.float64), rf: wp.float64,
               rec: wp.array2d(dtype=wp.float64), st: int, recf: wp.array2d(dtype=wp.float64), kf: int):
    """unified_sim.k_nodes_u with the end-face fillet switch (rf = 0: production) and records.
    rec[st] (st >= 0): 0-2 end-face normal force, 3-5 end-face friction force, 6-8 side normal force, 9-11 side friction force (force on the stick, N),
    12 end contacts, 13 side contacts, 14 torus contacts, 15 max end penetration, 16 max side penetration, 17 floor normal force, 18-19 sum x*fn, y*fn,
    20 floor contacts, 21 max floor penetration, 22 floor friction force magnitude sum, 23-24 sum of normal force magnitudes (end, side)."""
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
        ff = wp.float64(0.0)                                                                           # record
        if s > wp.float64(0.0):
            vn = vn - vt * (wp.min(mu_f * an * dt, s) / s)
            ff = m[i] * wp.min(mu_f * an * dt, s) / dt                                                 # record
        wp.atomic_add(en, 1, m[i] * an)
        wp.atomic_max(recf, kf, 1, pen); wp.atomic_add(recf, kf, 4, wp.float64(1.0))                  # record
        if st >= 0:                                                                                    # record
            wp.atomic_add(rec, st, 17, m[i] * an); wp.atomic_add(rec, st, 18, xi[0] * m[i] * an); wp.atomic_add(rec, st, 19, xi[1] * m[i] * an)
            wp.atomic_add(rec, st, 20, wp.float64(1.0)); wp.atomic_max(rec, st, 21, pen); wp.atomic_add(rec, st, 22, ff)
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
            inside = int(1)
            cls = int(0)                                                                               # 0 end face, 1 side wall
            tor = int(0)
            if rf > wp.float64(0.0) and d > rad - rf and h < rf:                                        # variant: torus corner of the fillet
                e0 = d - (rad - rf)
                e1 = h - rf
                le = wp.sqrt(e0 * e0 + e1 * e1)
                tor = int(1)
                if le < rf:
                    pe = rf - le
                    if le > wp.float64(1.0e-12):
                        n = (rv / d) * (e0 / le) + ax * (e1 / le)
                    if -wp.dot(n, ax) < wp.float64(0.70710678118654752):
                        cls = int(1)
                        mu_c = mu_sd
                else:
                    inside = int(0)
            elif pr < h and d > wp.float64(1.0e-9):
                n = rv / d
                pe = pr
                mu_c = mu_sd
                cls = int(1)
            if inside == 1:
                an = wc2 * pe
                dv = n * (dt * an)
                vrel = vn + dv - vs
                vt = vrel - wp.dot(vrel, n) * n
                s = wp.length(vt)
                if s > wp.float64(0.0):
                    dv = dv - vt * (wp.min(mu_c * an * dt, s) / s)
                vn = vn + dv
                wp.atomic_add(fs, 0, (-m[i] / dt) * dv)
                fn_ = (-m[i] * an) * n                                                                 # record
                ft_ = (-m[i] / dt) * dv - fn_                                                          # record
                wp.atomic_max(recf, kf, 0, pe); wp.atomic_add(recf, kf, 2, wp.float64(1.0))           # record
                wp.atomic_add(recf, kf, 3, wp.float64(cls)); wp.atomic_add(recf, kf, 5, wp.float64(tor))
                if st >= 0:                                                                            # record
                    o = cls * 6
                    wp.atomic_add(rec, st, o + 0, fn_[0]); wp.atomic_add(rec, st, o + 1, fn_[1]); wp.atomic_add(rec, st, o + 2, fn_[2])
                    wp.atomic_add(rec, st, o + 3, ft_[0]); wp.atomic_add(rec, st, o + 4, ft_[1]); wp.atomic_add(rec, st, o + 5, ft_[2])
                    wp.atomic_add(rec, st, 12 + cls, wp.float64(1.0)); wp.atomic_add(rec, st, 14, wp.float64(tor))
                    wp.atomic_max(rec, st, 15 + cls, pe)
                    wp.atomic_add(rec, st, 23 + cls, m[i] * an)
    v[i] = vn
    x[i] = xi + dt * vn
    f[i] = wp.vec3d()
    wp.atomic_add(en, 2, wp.float64(0.5) * m[i] * wp.dot(vn, vn))


@wp.kernel
def k_nodes_dv(x: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3d), f: wp.array(dtype=wp.vec3d), m: wp.array(dtype=wp.float64),
               dt: wp.float64, gvec: wp.vec3d, kdrag: wp.float64, zf: wp.float64, wc2: wp.float64, mu_f: wp.float64, en: wp.array(dtype=wp.float64),
               area: wp.array(dtype=wp.float64), rec: wp.array2d(dtype=wp.float64), st: int):
    """drop_sim.k_nodes with a gravity vector (gvec = (0, 0, -g_eff): production) and records rec[st]:
    0 Jn, 1-2 Jt, 3-5 sum x*jn, 6-8 sum x cross jt, 9-11 sum m x, 12 contacts, 13 stuck, 14 sum m*slip, 15 sum m (contact), 16 max pen,
    17 contact area, 18 penalty work, 19 friction work, 20 max friction work of one node, 21 internal-force work, 22 drag work, 23 gravity work
    (21-23: 0.5 dt F.(v_old + v_new) with v_new before contact, so 18 + 19 + 21 + 22 + 23 is the exact kinetic-energy change),
    24-27 copied from en after the step (elastic energy of the instantaneous branch, normal force, kinetic, penalty)."""
    i = wp.tid()
    vi = v[i]
    a = f[i] / m[i] + gvec - (kdrag * wp.length(vi)) * vi
    vn = vi + dt * a
    xr = x[i]                                                                                          # record (position before the update)
    vsum = vi + vn                                                                                     # record: exact split of the kinetic-energy change
    wp.atomic_add(rec, st, 21, wp.float64(0.5) * dt * wp.dot(f[i], vsum))                              # record: internal forces
    wp.atomic_add(rec, st, 22, wp.float64(0.5) * dt * m[i] * wp.dot(-(kdrag * wp.length(vi)) * vi, vsum))   # record: drag
    wp.atomic_add(rec, st, 23, wp.float64(0.5) * dt * m[i] * wp.dot(gvec, vsum))                       # record: gravity
    wp.atomic_add(rec, st, 9, m[i] * xr[0]); wp.atomic_add(rec, st, 10, m[i] * xr[1]); wp.atomic_add(rec, st, 11, m[i] * xr[2])
    pen = zf - x[i][2]
    if pen > wp.float64(0.0):
        an = wc2 * pen
        va = vn                                                                                        # record
        vn = vn + wp.vec3d(wp.float64(0.0), wp.float64(0.0), dt * an)
        wp.atomic_add(rec, st, 18, wp.float64(0.5) * m[i] * (wp.dot(vn, vn) - wp.dot(va, va)))          # record: penalty work
        vt = wp.vec3d(vn[0], vn[1], wp.float64(0.0))
        s = wp.length(vt)
        jn = m[i] * an * dt                                                                            # record
        jt = wp.vec3d()                                                                                # record
        slip = s                                                                                       # record
        wf = wp.float64(0.0)                                                                           # record
        if s > wp.float64(0.0):
            vb = vn                                                                                    # record
            vn = vn - vt * (wp.min(mu_f * an * dt, s) / s)
            jt = -(m[i] * (wp.min(mu_f * an * dt, s) / s)) * vt                                       # record
            slip = s - wp.min(mu_f * an * dt, s)                                                       # record
            wf = wp.float64(0.5) * m[i] * (wp.dot(vn, vn) - wp.dot(vb, vb))                           # record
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
        wp.atomic_add(rec, st, 17, area[i]); wp.atomic_add(rec, st, 19, wf); wp.atomic_max(rec, st, 20, wf)
    v[i] = vn
    x[i] = x[i] + dt * vn
    f[i] = wp.vec3d()
    wp.atomic_add(en, 2, wp.float64(0.5) * m[i] * wp.dot(vn, vn))                                     # kinetic energy


@wp.kernel
def k_copy_en(en: wp.array(dtype=wp.float64), rec: wp.array2d(dtype=wp.float64), st: int):
    rec[st, 24] = en[0]; rec[st, 25] = en[1]; rec[st, 26] = en[2]; rec[st, 27] = en[3]


def dt_rule(sim, E, nu, wc, dt_u9):
    """0.4 * stable step of this mesh, and wc * dt not above the production value (dt_u9 * 2e4)."""
    return min(0.4 * sim.dt_stable(E, nu), dt_u9 * 2.0e4 / wc)


def rigid(X, m, Vr):
    c = (m[:, None] * X).sum(0) / m.sum(); A = ((X - c) * m[:, None]).T @ (Vr - (m[:, None] * Vr).sum(0) / m.sum())
    U, _, Vt = np.linalg.svd(A); return U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt, c


def run_poke_var(self, E, nu, terms, X0, tips, axes, rad=0.010, length=0.19, mu_s=0.5, mu_side=0.0, mu_f=0.3, fps=30.0, dt=None, wc=2.0e4, z_floor=0.0,
                 gravity=9.81, settle=0.3, settle_damp=30.0, damp=0.0, skin_frac=0.0, anchors=None, rf=0.0, win=None, hooked=True, n_run=None):
    """UniSim.run_poke line for line (hooked=False: production kernels) plus: fillet rf, detailed records for frames win = (w0, w1),
    per-tet minimum J (over the window, and per frame of the window), anchor amounts and velocity jumps, rigid pose of every frame.
    n_run: stop after this many frames (the rest are not needed for the evaluation)."""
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
    gv = wp.vec3d(0.0, 0.0, -gravity)
    tips = np.asarray(tips, float); axes = np.asarray(axes, float); nf = len(tips) if n_run is None else min(len(tips), n_run)
    mu_ = wp.float64(mu); lnh_ = wp.float64(lnh); al_ = wp.float64(alpha); dt_ = wp.float64(dt); wc2 = wp.float64(wc * wc)
    w0, w1 = win if win is not None else (nf, nf - 1); nw = max(w1 - w0 + 1, 0)
    rec = wp.zeros((max(nw * sub, 1), NREC_PS), dtype=wp.float64, device=d); recf = wp.zeros((nf, NREC_PF), dtype=wp.float64, device=d)
    jrun = wp.array(np.full(ne, 1.0e9), dtype=wp.float64, device=d); jstep = wp.zeros(ne, dtype=wp.int32, device=d)
    jfr = wp.array(np.full(ne, 1.0e9), dtype=wp.float64, device=d)
    ctr = dict(st=-1, kf=0, gst=0)

    def step(tp, ux, vel, dmp):
        if hooked:
            wp.launch(k_tets_rec, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, mu_, lnh_, al_, nt, g_, dec, cf, Sprev, hist, f, en, jrun, jstep, jfr, ctr["gst"]], device=d)
        else:
            wp.launch(DS.k_tets, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, mu_, lnh_, al_, nt, g_, dec, cf, Sprev, hist, f, en], device=d)
        args = [x, v, f, wm, dt_, gv, wp.float64(dmp), wp.float64(0.0), wp.float64(z_floor), wc2, wp.float64(mu_f),
                wp.vec3d(*tp), wp.vec3d(*ux), wp.float64(rad), wp.float64(length), wp.vec3d(*vel), wp.float64(mu_s), wp.float64(mu_side), fs, en]
        if hooked:
            wp.launch(k_nodes_pv, dim=len(self.V), inputs=args + [wp.float64(rf), rec, ctr["st"], recf, ctr["kf"]], device=d)
        else:
            wp.launch(US.k_nodes_u, dim=len(self.V), inputs=args, device=d)
        ctr["gst"] += 1

    zero = (0.0, 0.0, 0.0)
    for _ in range(int(round(settle / dt))):
        step(tips[0], axes[0], zero, settle_damp)
    ctr["gst"] = 0
    Rf = np.zeros((nf, 3, 3)); Cf = np.zeros((nf, 3)); F = np.zeros((nf, 3)); Ff = np.zeros(nf); anc = {}
    Xw = np.zeros((nw, len(self.V), 3), np.float32); JF = np.zeros((nw, ne), np.float32)
    X = x.numpy(); Rf[0], Cf[0] = rigid(X, mn, self.V); Xs0 = X.astype(np.float32)
    for k in range(1, nf):
        fs.zero_(); en.zero_(); vel = (tips[k] - tips[k - 1]) * fps; ctr["kf"] = k
        inw = w0 <= k <= w1
        if k == w0:
            jrun.assign(np.full(ne, 1.0e9)); ctr["gst"] = 0
        if inw:
            jfr.assign(np.full(ne, 1.0e9))
        for s in range(sub):
            ctr["st"] = (k - w0) * sub + s if inw else -1
            w = (s + 1) / sub; tp = (1 - w) * tips[k - 1] + w * tips[k]; ux = (1 - w) * axes[k - 1] + w * axes[k]; ux = ux / np.linalg.norm(ux)
            step(tp, ux, vel, damp)
        if anchors and k in anchors:
            vb = v.numpy(); xb = x.numpy()
            yaw, sh = HK_anchor(self, x, v, *anchors[k], mn)
            va = v.numpy(); anc[k] = dict(yaw_deg=yaw, shift_m=sh, dKE_J=float(0.5 * (mn * ((va**2).sum(1) - (vb**2).sum(1))).sum()),
                                          dv_max=float(np.linalg.norm(va - vb, axis=1).max()), v_com_before=((mn[:, None] * vb).sum(0) / mn.sum()).tolist(),
                                          v_com_after=((mn[:, None] * va).sum(0) / mn.sum()).tolist())
        X = x.numpy(); Rf[k], Cf[k] = rigid(X, mn, self.V); F[k] = np.array(fs.numpy()[0]) / sub; Ff[k] = en.numpy()[1] / sub
        if inw:
            Xw[k - w0] = X; JF[k - w0] = jfr.numpy()
    RF = recf.numpy(); RF[:, 2:6] /= sub
    return dict(F=F, Ffloor=Ff, dt=dt, sub=sub, rec=rec.numpy(), recf=RF, anchors=anc, R=Rf, c=Cf, Xw=Xw, JF=JF, jrun=jrun.numpy(), jstep=jstep.numpy(),
                win=(w0, w1), nf=nf, X0s=Xs0)


def HK_anchor(self, x, v, Rt, pt, m):
    """UniSim.anchor, verbatim, returning the applied yaw (deg) and horizontal shift (m)."""
    X = x.numpy(); Vv = v.numpy(); c = (m[:, None] * X).sum(0) / m.sum(); A = ((X - c) * m[:, None]).T @ (self.V - (m[:, None] * self.V).sum(0) / m.sum())
    U, _, Vt = np.linalg.svd(A); Rs = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt; dR = np.asarray(Rt) @ Rs.T
    a = np.arctan2(dR[1, 0], dR[0, 0]); Rz = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    Xn = (X - c) @ Rz.T + c; Xn[:, :2] += np.asarray(pt)[:2] - c[:2]
    x.assign(wp.array(Xn, dtype=wp.vec3d, device=self.device)); v.assign(wp.array(Vv @ Rz.T, dtype=wp.vec3d, device=self.device))
    return float(np.degrees(a)), (np.asarray(pt)[:2] - c[:2]).tolist()


def node_area(sim):
    ta = 0.5 * np.linalg.norm(np.cross(sim.V[sim.tri[:, 1]] - sim.V[sim.tri[:, 0]], sim.V[sim.tri[:, 2]] - sim.V[sim.tri[:, 0]]), axis=1)
    a = np.zeros(len(sim.V)); np.add.at(a, sim.tri.ravel(), np.repeat(ta / 3.0, 3)); return a


def run_drop_var(self, E, nu, terms, mu_f, c0, R0, v0, w0, n_frames, z_floor=0.0, g_eff=9.81, kdrag=0.0, fps=60.0, dt=2.5e-5, wc=2.0e4, diag=20,
                 skin_frac=0.0, gvec=None, hooked=True, v_nodes=None):
    """DropSim.run line for line (hooked=False: production kernels; then gvec must be None) plus gravity vector and per-substep records.
    v_nodes: optional initial node velocities (replaces the rigid start velocity; used by the incline test, which starts at rest)."""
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
    vel = np.asarray(v0, float) + np.cross(np.asarray(w0, float), x0 - np.asarray(c0, float)) if v_nodes is None else np.asarray(v_nodes, float)
    x = wp.array(x0, dtype=wp.vec3d, device=d); v = wp.array(vel, dtype=wp.vec3d, device=d); f = wp.zeros(len(self.V), dtype=wp.vec3d, device=d)
    en = wp.zeros(4, dtype=wp.float64, device=d)
    gv = wp.vec3d(0.0, 0.0, -g_eff) if gvec is None else wp.vec3d(*[float(u) for u in gvec])
    area = wp.array(node_area(self), dtype=wp.float64, device=d)
    X = np.zeros((n_frames, len(self.V), 3), np.float32); X[0] = x0; D = []
    rec = wp.zeros(((n_frames - 1) * sub, NREC_D), dtype=wp.float64, device=d)
    jrun = wp.array(np.full(ne, 1.0e9), dtype=wp.float64, device=d); jstep = wp.zeros(ne, dtype=wp.int32, device=d); jfr = wp.array(np.full(ne, 1.0e9), dtype=wp.float64, device=d)
    JF = np.zeros((n_frames, ne), np.float32); JF[0] = 1.0
    step = 0
    for k in range(1, n_frames):
        if hooked:
            jfr.assign(np.full(ne, 1.0e9))
        for _ in range(sub):
            r_ = step % diag == 0
            if hooked:
                en.zero_()
                wp.launch(k_tets_rec, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, mu, lnh, alpha, nt, g, dec, cf, Sprev, hist, f, en, jrun, jstep, jfr, step], device=d)
                wp.launch(k_nodes_dv, dim=len(self.V), inputs=[x, v, f, wm, dt, gv, kdrag, z_floor, wc * wc, mu_f, en, area, rec, step], device=d)
                wp.launch(k_copy_en, dim=1, inputs=[en, rec, step], device=d)
                if r_:
                    e = en.numpy(); D.append((step * dt, e[0], e[2], e[3], e[1]))
            else:
                if r_:
                    en.zero_()
                wp.launch(DS.k_tets, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, mu, lnh, alpha, nt, g, dec, cf, Sprev, hist, f, en], device=d)
                wp.launch(DS.k_nodes, dim=len(self.V), inputs=[x, v, f, wm, dt, g_eff, kdrag, z_floor, wc * wc, mu_f, en], device=d)
                if r_:
                    e = en.numpy(); D.append((step * dt, e[0], e[2], e[3], e[1]))
            step += 1
        X[k] = x.numpy()
        if hooked:
            JF[k] = jfr.numpy()
    D = np.array(D)
    return dict(x=X, t=D[:, 0], e_el=D[:, 1], e_kin=D[:, 2], e_pen=D[:, 3], fn=D[:, 4], dt=dt, sub=sub, rec=rec.numpy(), M=float(mn.sum()),
                JF=JF, jrun=jrun.numpy(), jstep=jstep.numpy())
