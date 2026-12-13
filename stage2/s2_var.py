"""Stage 2 variant module. Production code (unified_sim.py, drop_sim.py) is imported and never changed. Every switch defaults to the
production behaviour; with all switches off the kernels reduce to the production statements (checked on the GPU, see s2_runs.py verify).

Switches
  cmode   contact law: 0 = production (acceleration wc^2 * penetration, i.e. force = node mass * wc^2 * pen);
          1 = per area (force = k_A * A_i * pen, acceleration = wc2n[i] * pen with wc2n[i] = k_A * A_i / m_i). A_i = lumped outer-surface area
          of the node (one third of each surface triangle); nodes off the surface use (lumped volume)^(2/3).
  zeta    normal contact damping as a fraction of the node's critical damping (2 zeta omega_i, omega_i = sqrt(wc2_i)); acts only while the node
          penetrates; the total normal acceleration is clipped at 0 (no tension). zeta = 0: production.
  mat     elastic branch: 0 = production stable neo-Hookean; 1 = one-term hyperfoam with beta = 0:
          W = sum_i w(lambda_i), w(l) = (2 mu / a^2)(l^a - 1) - (2 mu / a) ln l, principal Kirchhoff stress (2 mu / a)(l^a - 1);
          principal stretches from the SVD (warp svd3 returns rotations U, V and puts the sign of det F on the smallest singular value);
          below l_min = 0.05 dw/dl is extrapolated linearly (w quadratically). The relaxation (Prony on the PK2 of the elastic branch) is
          the production code, applied to the hyperfoam stress.
  rf      stick end-face fillet radius (stage 1; 0 = production).
Time step   dt = min(0.4 * elastic stable step, 0.9 / max_i omega_i) (cmode 1) or the production rule (cmode 0). For the hyperfoam the elastic
            step is re-evaluated every frame from the largest current tangent d^2 w / d l^2 over all tets (times a margin of 1.5).
"""
import numpy as np
import warp as wp
import drop_sim as DS
import unified_sim as US
import s1_var as SV

wp.config.quiet = True
NREC_PF = 25    # poke, per window frame, summed over the substeps (forces) or max (penetrations): same columns as s1_var.k_nodes_pv
NREC_D = 28     # drop, per substep: same columns as s1_var.k_nodes_dv


@wp.func
def hf_dw(l: wp.float64, mu: wp.float64, a: wp.float64, lmin: wp.float64):
    c = wp.float64(2.0) * mu / a
    if l >= lmin:
        return c * (wp.pow(l, a - wp.float64(1.0)) - wp.float64(1.0) / l)
    d0 = c * (wp.pow(lmin, a - wp.float64(1.0)) - wp.float64(1.0) / lmin)
    d2 = c * ((a - wp.float64(1.0)) * wp.pow(lmin, a - wp.float64(2.0)) + wp.float64(1.0) / (lmin * lmin))
    return d0 + d2 * (l - lmin)


@wp.func
def hf_w(l: wp.float64, mu: wp.float64, a: wp.float64, lmin: wp.float64):
    c = wp.float64(2.0) * mu / a
    if l >= lmin:
        return c / a * (wp.pow(l, a) - wp.float64(1.0)) - c * wp.log(l)
    w0 = c / a * (wp.pow(lmin, a) - wp.float64(1.0)) - c * wp.log(lmin)
    d0 = c * (wp.pow(lmin, a - wp.float64(1.0)) - wp.float64(1.0) / lmin)
    d2 = c * ((a - wp.float64(1.0)) * wp.pow(lmin, a - wp.float64(2.0)) + wp.float64(1.0) / (lmin * lmin))
    t = l - lmin
    return w0 + d0 * t + wp.float64(0.5) * d2 * t * t


@wp.func
def hf_d2(l: wp.float64, mu: wp.float64, a: wp.float64, lmin: wp.float64):
    c = wp.float64(2.0) * mu / a
    ll = wp.max(l, lmin)
    return c * ((a - wp.float64(1.0)) * wp.pow(ll, a - wp.float64(2.0)) + wp.float64(1.0) / (ll * ll))


@wp.kernel
def k_tets_v2(x: wp.array(dtype=wp.vec3d), tets: wp.array2d(dtype=wp.int32), Dmi: wp.array(dtype=wp.mat33d), vol: wp.array(dtype=wp.float64),
              mu: wp.float64, lnh: wp.float64, alpha: wp.float64, nterm: int, g: wp.array(dtype=wp.float64), dec: wp.array(dtype=wp.float64),
              cf: wp.array(dtype=wp.float64), Sprev: wp.array(dtype=wp.mat33d), hist: wp.array2d(dtype=wp.mat33d), f: wp.array(dtype=wp.vec3d),
              en: wp.array(dtype=wp.float64), jrun: wp.array(dtype=wp.float64), jstep: wp.array(dtype=wp.int32), jfr: wp.array(dtype=wp.float64), st: int,
              mat: int, hmu: wp.float64, ha: wp.float64, hlmin: wp.float64, kmax: wp.array(dtype=wp.float64)):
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
    psi = wp.float64(0.5) * mu * (wp.dot(f0, f0) + wp.dot(f1, f1) + wp.dot(f2, f2) - wp.float64(3.0)) + wp.float64(0.5) * lnh * (J - alpha) * (J - alpha) \
        - wp.float64(0.5) * lnh * (wp.float64(1.0) - alpha) * (wp.float64(1.0) - alpha)
    if mat == 1:                                                                                       # variant: hyperfoam, beta = 0
        U = wp.mat33d(); s = wp.vec3d(); V = wp.mat33d()
        wp.svd3(F, U, s, V)
        dw = wp.vec3d(hf_dw(s[0], hmu, ha, hlmin), hf_dw(s[1], hmu, ha, hlmin), hf_dw(s[2], hmu, ha, hlmin))
        Pe = U * wp.diag(dw) * wp.transpose(V)
        psi = hf_w(s[0], hmu, ha, hlmin) + hf_w(s[1], hmu, ha, hlmin) + hf_w(s[2], hmu, ha, hlmin)
        kt = wp.max(hf_d2(s[0], hmu, ha, hlmin), wp.max(hf_d2(s[1], hmu, ha, hlmin), hf_d2(s[2], hmu, ha, hlmin)))
        wp.atomic_max(kmax, 0, kt)                                                                     # record (time step control)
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
    wp.atomic_add(en, 0, vol[e] * psi)


@wp.kernel
def k_nodes_pv2(x: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3d), f: wp.array(dtype=wp.vec3d), m: wp.array(dtype=wp.float64),
                dt: wp.float64, g: wp.vec3d, damp: wp.float64, kdrag: wp.float64, zf: wp.float64, wc2: wp.float64, mu_f: wp.float64,
                tip: wp.vec3d, ax: wp.vec3d, rad: wp.float64, length: wp.float64, vs: wp.vec3d, mu_s: wp.float64, mu_sd: wp.float64,
                fs: wp.array(dtype=wp.vec3d), en: wp.array(dtype=wp.float64), rf: wp.float64,
                rec: wp.array2d(dtype=wp.float64), st: int, recf: wp.array2d(dtype=wp.float64), kf: int,
                cmode: int, wc2n: wp.array(dtype=wp.float64), zeta: wp.float64):
    """s1_var.k_nodes_pv (fillet, records) with the contact-law and damping switches. Records: rec[st] (st = window frame, -1 outside),
    summed over the substeps: same columns as s1_var.k_nodes_pv."""
    i = wp.tid()
    vi = v[i]
    a = f[i] / m[i] + g - (kdrag * wp.length(vi)) * vi - damp * vi
    vn = vi + dt * a
    xi = x[i]
    k2 = wc2                                                                                           # variant: contact law
    if cmode == 1:
        k2 = wc2n[i]
    pen = zf - xi[2]
    if pen > wp.float64(0.0):                                                                          # floor
        an = k2 * pen
        if zeta > wp.float64(0.0):                                                                     # variant: normal damping, no tension
            an = wp.max(an - wp.float64(2.0) * zeta * wp.sqrt(k2) * vn[2], wp.float64(0.0))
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
            cls = int(0)
            tor = int(0)
            if rf > wp.float64(0.0) and d > rad - rf and h < rf:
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
                an = k2 * pe
                if zeta > wp.float64(0.0):                                                             # variant: normal damping, no tension
                    an = wp.max(an - wp.float64(2.0) * zeta * wp.sqrt(k2) * wp.dot(vn - vs, n), wp.float64(0.0))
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
def k_nodes_dv2(x: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3d), f: wp.array(dtype=wp.vec3d), m: wp.array(dtype=wp.float64),
                dt: wp.float64, gvec: wp.vec3d, kdrag: wp.float64, zf: wp.float64, wc2: wp.float64, mu_f: wp.float64, en: wp.array(dtype=wp.float64),
                area: wp.array(dtype=wp.float64), rec: wp.array2d(dtype=wp.float64), st: int,
                cmode: int, wc2n: wp.array(dtype=wp.float64), zeta: wp.float64):
    """s1_var.k_nodes_dv (gravity vector, records; columns as there) with the contact-law and damping switches."""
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
    k2 = wc2                                                                                           # variant: contact law
    if cmode == 1:
        k2 = wc2n[i]
    pen = zf - x[i][2]
    if pen > wp.float64(0.0):
        an = k2 * pen
        if zeta > wp.float64(0.0):                                                                     # variant: normal damping, no tension
            an = wp.max(an - wp.float64(2.0) * zeta * wp.sqrt(k2) * vn[2], wp.float64(0.0))
        va = vn                                                                                        # record
        vn = vn + wp.vec3d(wp.float64(0.0), wp.float64(0.0), dt * an)
        wp.atomic_add(rec, st, 18, wp.float64(0.5) * m[i] * (wp.dot(vn, vn) - wp.dot(va, va)))          # record: penalty (+damping) work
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
        wp.atomic_add(en, 3, wp.float64(0.5) * m[i] * k2 * pen * pen)                                 # penalty energy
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


# ---------------------------------------------------------------------------------------------------------------------------------- helpers
def node_area_all(sim):
    """Outer-surface lumped area per node; nodes off the surface: (lumped volume)^(2/3)."""
    a = SV.node_area(sim); vol = np.zeros(len(sim.V)); np.add.at(vol, sim.T.ravel(), np.repeat(sim.vol / 4.0, 4))
    off = a <= 0.0; a[off] = vol[off] ** (2.0 / 3.0); return a


def wc2_nodes(sim, kA, skin_frac=0.0):
    return kA * node_area_all(sim) / sim.masses(skin_frac)


def contact_dt(sim, kA, surf_only=True):
    w2 = wc2_nodes(sim, kA); s = np.unique(sim.tri) if surf_only else np.arange(len(sim.V)); return 0.9 / np.sqrt(w2[s].max()), float(np.sqrt(w2[s].max()))


def prony_arrays(terms, dt, d):
    g = wp.array([t[0] for t in terms] or [0.0], dtype=wp.float64, device=d)
    dec = wp.array([np.exp(-dt / t[1]) for t in terms] or [0.0], dtype=wp.float64, device=d)
    cf = wp.array([(1.0 - np.exp(-dt / t[1])) / (dt / t[1]) for t in terms] or [0.0], dtype=wp.float64, device=d)
    return g, dec, cf


def hf_dt(sim, kt, margin=1.5):
    """0.4 * stable step for the current largest tangent d2w/dl2 (reference configuration): alt_min / sqrt(kt / rho)."""
    return 0.4 * sim.alt / np.sqrt(margin * kt / sim.rho)


def run_poke_v2(self, E, nu, terms, X0, tips, axes, rad=0.010, length=0.19, mu_s=0.5, mu_side=0.0, mu_f=0.3, fps=30.0, dt=None, wc=2.0e4, z_floor=0.0,
                gravity=9.81, settle=0.3, settle_damp=30.0, damp=0.0, skin_frac=0.0, anchors=None, rf=0.0, win=None, hooked=True, n_run=None,
                cmode=0, kA=None, zeta=0.0, mat=0, hmu=0.0, ha=2.0, hlmin=0.05, sub_cap=24):
    """UniSim.run_poke line for line (hooked=False: production kernels) plus the stage 2 switches. Per-frame records in the window
    (forces summed over the substeps and divided by sub at the end; penetrations as maxima); per-tet minimum J over the window and per frame;
    anchor amounts; rigid pose of every frame; time step per frame."""
    d = self.device; mu, lam = DS.lame(E, nu); lnh = lam + mu; alpha = 1.0 + mu / lnh
    dts = 0.4 * self.dt_stable(E, nu, skin_frac); dt = min(dt or dts, dts, 0.9 / wc)
    w2n = wc2_nodes(self, kA, skin_frac) if cmode == 1 else np.zeros(len(self.V))
    if cmode == 1:
        dt = min(dt, contact_dt(self, kA)[0])
    sub = int(np.ceil(1.0 / fps / dt)); dt = 1.0 / fps / sub; sub0 = sub
    terms = [(float(gg), float(t)) for gg, t in terms]; nt = len(terms)
    g_, dec, cf = prony_arrays(terms, dt, d)
    ne = len(self.T)
    Sprev = wp.zeros(ne, dtype=wp.mat33d, device=d); hist = wp.zeros((ne, max(nt, 1)), dtype=wp.mat33d, device=d)
    mn = self.masses(skin_frac); wm = wp.array(mn, dtype=wp.float64, device=d); w2a = wp.array(w2n, dtype=wp.float64, device=d)
    x = wp.array(np.asarray(X0, float), dtype=wp.vec3d, device=d); v = wp.zeros(len(self.V), dtype=wp.vec3d, device=d)
    f = wp.zeros(len(self.V), dtype=wp.vec3d, device=d); en = wp.zeros(4, dtype=wp.float64, device=d); fs = wp.zeros(1, dtype=wp.vec3d, device=d)
    gv = wp.vec3d(0.0, 0.0, -gravity)
    tips = np.asarray(tips, float); axes = np.asarray(axes, float); nf = len(tips) if n_run is None else min(len(tips), n_run)
    mu_ = wp.float64(mu); lnh_ = wp.float64(lnh); al_ = wp.float64(alpha); wc2 = wp.float64(wc * wc)
    w0, w1 = win if win is not None else (nf, nf - 1); nw = max(w1 - w0 + 1, 0)
    rec = wp.zeros((max(nw, 1), NREC_PF), dtype=wp.float64, device=d); recf = wp.zeros((nf, 6), dtype=wp.float64, device=d)
    jrun = wp.array(np.full(ne, 1.0e9), dtype=wp.float64, device=d); jstep = wp.zeros(ne, dtype=wp.int32, device=d)
    jfr = wp.array(np.full(ne, 1.0e9), dtype=wp.float64, device=d); kmax = wp.zeros(1, dtype=wp.float64, device=d)
    ctr = dict(st=-1, kf=0, gst=0, dt=dt)

    def step(tp, ux, vel, dmp):
        dt_ = wp.float64(ctr["dt"])
        if hooked:
            wp.launch(k_tets_v2, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, mu_, lnh_, al_, nt, g_, dec, cf, Sprev, hist, f, en, jrun, jstep, jfr, ctr["gst"],
                                                 mat, wp.float64(hmu), wp.float64(ha), wp.float64(hlmin), kmax], device=d)
        else:
            wp.launch(DS.k_tets, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, mu_, lnh_, al_, nt, g_, dec, cf, Sprev, hist, f, en], device=d)
        args = [x, v, f, wm, dt_, gv, wp.float64(dmp), wp.float64(0.0), wp.float64(z_floor), wc2, wp.float64(mu_f),
                wp.vec3d(*tp), wp.vec3d(*ux), wp.float64(rad), wp.float64(length), wp.vec3d(*vel), wp.float64(mu_s), wp.float64(mu_side), fs, en]
        if hooked:
            wp.launch(k_nodes_pv2, dim=len(self.V), inputs=args + [wp.float64(rf), rec, ctr["st"], recf, ctr["kf"], cmode, w2a, wp.float64(zeta)], device=d)
        else:
            wp.launch(US.k_nodes_u, dim=len(self.V), inputs=args, device=d)
        ctr["gst"] += 1

    zero = (0.0, 0.0, 0.0)
    for _ in range(int(round(settle / dt))):
        step(tips[0], axes[0], zero, settle_damp)
    ctr["gst"] = 0
    Rf = np.zeros((nf, 3, 3)); Cf = np.zeros((nf, 3)); F = np.zeros((nf, 3)); Ff = np.zeros(nf); anc = {}; DTf = np.zeros(nf); KT = np.zeros(nf)
    Xw = np.zeros((nw, len(self.V), 3), np.float32); JF = np.zeros((nw, ne), np.float32); SUBw = np.zeros(nw)
    X = x.numpy(); Rf[0], Cf[0] = SV.rigid(X, mn, self.V)
    kt_prev = float(kmax.numpy()[0]); CAP = [sub0]
    for k in range(1, nf):
        if mat == 1:                                                                                   # adapt the step to the current tangent
            dte = hf_dt(self, max(kt_prev, 2.0 * hmu))                                                  # 2 mu: tangent at rest
            dtn = min(dts, dte, contact_dt(self, kA)[0] if cmode == 1 else 0.9 / wc)
            subn = int(np.ceil(1.0 / fps / dtn)); CAP[0] = max(CAP[0], subn)
            subn = min(subn, sub_cap * sub0)
            if subn != sub:
                sub = subn; ctr["dt"] = 1.0 / fps / sub; g_, dec, cf = prony_arrays(terms, ctr["dt"], d)
            kmax.zero_()
        fs.zero_(); en.zero_(); vel = (tips[k] - tips[k - 1]) * fps; ctr["kf"] = k
        inw = w0 <= k <= w1
        if k == w0:
            jrun.assign(np.full(ne, 1.0e9)); ctr["gst"] = 0
        if inw:
            jfr.assign(np.full(ne, 1.0e9))
        ctr["st"] = (k - w0) if inw else -1
        for s in range(sub):
            w = (s + 1) / sub; tp = (1 - w) * tips[k - 1] + w * tips[k]; ux = (1 - w) * axes[k - 1] + w * axes[k]; ux = ux / np.linalg.norm(ux)
            step(tp, ux, vel, damp)
        if mat == 1:
            kt_prev = float(kmax.numpy()[0]); KT[k] = kt_prev
        if anchors and k in anchors:
            vb = v.numpy()
            yaw, sh = SV.HK_anchor(self, x, v, *anchors[k], mn)
            va = v.numpy(); anc[k] = dict(yaw_deg=yaw, shift_m=sh, dKE_J=float(0.5 * (mn * ((va**2).sum(1) - (vb**2).sum(1))).sum()), dv_max=float(np.linalg.norm(va - vb, axis=1).max()))
        X = x.numpy(); Rf[k], Cf[k] = SV.rigid(X, mn, self.V); F[k] = np.array(fs.numpy()[0]) / sub; Ff[k] = en.numpy()[1] / sub; DTf[k] = ctr["dt"]
        if inw:
            Xw[k - w0] = X; JF[k - w0] = jfr.numpy(); SUBw[k - w0] = sub
    R = rec.numpy(); RF = recf.numpy()
    if nw:
        sums = [c for c in range(NREC_PF) if c not in (15, 16, 21)]
        R[:, sums] /= SUBw[:, None]
    return dict(F=F, Ffloor=Ff, dt=dt, sub=sub0, rec=R, recf=RF, anchors=anc, R=Rf, c=Cf, Xw=Xw, JF=JF, jrun=jrun.numpy(), jstep=jstep.numpy(),
                win=(w0, w1), nf=nf, dt_frames=DTf, kt_frames=KT, sub_w=SUBw, sub_needed_max=CAP[0], sub_cap=sub_cap * sub0)


def run_drop_v2(self, E, nu, terms, mu_f, c0, R0, v0, w0, n_frames, z_floor=0.0, g_eff=9.81, kdrag=0.0, fps=60.0, dt=2.5e-5, wc=2.0e4, diag=20,
                skin_frac=0.0, gvec=None, hooked=True, v_nodes=None, cmode=0, kA=None, zeta=0.0, mat=0, hmu=0.0, ha=2.0, hlmin=0.05, sub_cap=24):
    """DropSim.run line for line (hooked=False: production kernels) plus the stage 2 switches and per-substep records (columns of k_nodes_dv)."""
    d = self.device; mu, lam = DS.lame(E, nu); lnh = lam + mu; alpha = 1.0 + mu / lnh
    if cmode == 1:
        dt = min(dt, contact_dt(self, kA)[0])
    sub = int(np.ceil(1.0 / fps / dt)); dt = 1.0 / fps / sub; sub0 = sub
    assert dt < 0.5 * self.dt_stable(E, nu, skin_frac), "time step too large for this stiffness and mesh"
    assert dt * wc < 1.0 or cmode == 1
    terms = [(float(g), float(t)) for g, t in terms]; nt = len(terms)
    g, dec, cf = prony_arrays(terms, dt, d)
    ne = len(self.T)
    Sprev = wp.zeros(ne, dtype=wp.mat33d, device=d); hist = wp.zeros((ne, max(nt, 1)), dtype=wp.mat33d, device=d)
    mn = self.masses(skin_frac); wm = wp.array(mn, dtype=wp.float64, device=d); com = (mn[:, None] * self.V).sum(0) / mn.sum()
    w2a = wp.array(wc2_nodes(self, kA, skin_frac) if cmode == 1 else np.zeros(len(self.V)), dtype=wp.float64, device=d)
    x0 = np.asarray(c0, float) + (self.V - com) @ np.asarray(R0, float).T
    vel = np.asarray(v0, float) + np.cross(np.asarray(w0, float), x0 - np.asarray(c0, float)) if v_nodes is None else np.asarray(v_nodes, float)
    x = wp.array(x0, dtype=wp.vec3d, device=d); v = wp.array(vel, dtype=wp.vec3d, device=d); f = wp.zeros(len(self.V), dtype=wp.vec3d, device=d)
    en = wp.zeros(4, dtype=wp.float64, device=d)
    gv = wp.vec3d(0.0, 0.0, -g_eff) if gvec is None else wp.vec3d(*[float(u) for u in gvec])
    area = wp.array(SV.node_area(self), dtype=wp.float64, device=d)
    X = np.zeros((n_frames, len(self.V), 3), np.float32); X[0] = x0; D = []
    nrow = (n_frames - 1) * sub0 * (sub_cap if mat == 1 else 1)
    rec = wp.zeros((nrow, NREC_D), dtype=wp.float64, device=d)
    jrun = wp.array(np.full(ne, 1.0e9), dtype=wp.float64, device=d); jstep = wp.zeros(ne, dtype=wp.int32, device=d); jfr = wp.array(np.full(ne, 1.0e9), dtype=wp.float64, device=d)
    kmax = wp.zeros(1, dtype=wp.float64, device=d)
    JF = np.zeros((n_frames, ne), np.float32); JF[0] = 1.0; DTs = []
    step = 0; kt_prev = 0.0; CAP = [sub0]
    for k in range(1, n_frames):
        if mat == 1 and kt_prev > 0:
            dtn = min(1.0 / fps / sub0, hf_dt(self, kt_prev))
            subn = int(np.ceil(1.0 / fps / dtn)); CAP[0] = max(CAP[0], subn)
            subn = min(subn, sub_cap * sub0)
            if subn != sub:
                sub = subn; dt = 1.0 / fps / sub; g, dec, cf = prony_arrays(terms, dt, d)
        if mat == 1:
            kmax.zero_()
        if hooked:
            jfr.assign(np.full(ne, 1.0e9))
        for _ in range(sub):
            r_ = step % diag == 0
            if hooked:
                en.zero_()
                wp.launch(k_tets_v2, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, mu, lnh, alpha, nt, g, dec, cf, Sprev, hist, f, en, jrun, jstep, jfr, step,
                                                     mat, wp.float64(hmu), wp.float64(ha), wp.float64(hlmin), kmax], device=d)
                wp.launch(k_nodes_dv2, dim=len(self.V), inputs=[x, v, f, wm, dt, gv, kdrag, z_floor, wc * wc, mu_f, en, area, rec, step, cmode, w2a, wp.float64(zeta)], device=d)
                wp.launch(SV.k_copy_en, dim=1, inputs=[en, rec, step], device=d)
                if r_:
                    e = en.numpy(); D.append((step * dt, e[0], e[2], e[3], e[1]))
            else:
                if r_:
                    en.zero_()
                wp.launch(DS.k_tets, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, mu, lnh, alpha, nt, g, dec, cf, Sprev, hist, f, en], device=d)
                wp.launch(DS.k_nodes, dim=len(self.V), inputs=[x, v, f, wm, dt, g_eff, kdrag, z_floor, wc * wc, mu_f, en], device=d)
                if r_:
                    e = en.numpy(); D.append((step * dt, e[0], e[2], e[3], e[1]))
            DTs.append(dt); step += 1
        if mat == 1:
            kt_prev = float(kmax.numpy()[0])
        X[k] = x.numpy()
        if hooked:
            JF[k] = jfr.numpy()
    D = np.array(D)
    return dict(x=X, t=D[:, 0], e_el=D[:, 1], e_kin=D[:, 2], e_pen=D[:, 3], fn=D[:, 4], dt=dt, sub=sub0, rec=rec.numpy()[:step], M=float(mn.sum()),
                JF=JF, jrun=jrun.numpy(), jstep=jstep.numpy(), dts=np.array(DTs), sub_needed_max=CAP[0], sub_cap=sub_cap * sub0)
