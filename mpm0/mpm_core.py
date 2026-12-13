"""mpm0 core: explicit MLS-MPM (quadratic B-splines, APIC) for the FoamDice foam law (law 1 of stage4/s4_var.py with the stage 5 hysteresis
bookkeeping), float32 state, several non-interacting instances in one run (own grid slab, material, friction, contact mode and gravity each).
One step: particles -> grid (mass, momentum, stress, gravity, penalty contact) -> grid (damping, contact, friction) -> particles (v, C, F, x).
Rigid bodies (shared by the instances): a table z <= zf and a flat-ended cylinder (tip, axis, radius, length; a large radius makes it a plate).
Contact of a body with a rigid surface, per instance:
  (lg: friction dissipation, impulse x sliding speed left after the correction, per instance: 0 floor A, 1 floor B, 2 stick A, 3 stick B.)
  A (mode 1): grid boundary condition. A node inside the rigid body loses the part of its relative velocity that goes into the body; Coulomb
     friction limited by that normal impulse.
  B (mode 2): particle penalty. Every particle of the outer band (reference depth d0 < 2 l0 below the surface) carries its surface point
     x_s = x_p + F_p d0 N0 and the area A_p = V_p (1 - d0 / (2 l0)) / l0 (linear depth weight, sums to the surface area); normal force k_A A_p pen(x_s), sent to the grid
     with the particle's weights. Friction on the grid: a node gets the Coulomb capacity sum(w mu f_n) and loses relative tangential velocity
     up to that impulse (so a node that carries enough normal force sticks exactly, as a FEM contact node does). Inner particles: the same test on
     their centre (area V_p^(2/3)), a safety net that should never act.
Time step: dt0 = ccfl h / c0, c0^2 = max(E0, E_t) / rho (ccfl 0.3). Stability bound used for everything else: c_p dt / h <= clim (0.65; the
unloading tangent right after a load reversal is up to 4.2 E0, c_p up to 2.05 c0, which dt0 still covers). Pokes: fixed step dt0, selective
mass scaling per particle (inertial mass m s_p, s_p = max(1, (c_p dt / (clim h))^2), gravity on the true mass). Drops: no mass scaling,
step min(dt0, clim h / c_max) from the current largest c_p.
c_p^2 = max_i lambda_i^2 T_i / rho0 (T_i: principal tangent incl. the hysteresis term) is the spatial wave speed of the particle.
"""
import math, time, numpy as np, warp as wp

wp.config.quiet = True
PSP, PEP, PETA, PDD, PET, PHH, PHS, PLMIN, PG1, PG2, PRHO = range(11); NPAR = 11
CMUF, CMUE, CMUS, CMODF, CMODS, CGX, CGY, CGZ = range(8); NCP = 8


@wp.func
def sf1(l: float, sp: float, ep: float, eta: float, dd: float, et: float, lmin: float):
    """Law 1, one principal stretch: (w', w'', w); s4_var.sf_f."""
    if l >= 1.0:
        il = 1.0 / l
        return wp.vec3(0.5 * et * (l - il), 0.5 * et * (1.0 + il * il), 0.5 * et * (0.5 * (l * l - 1.0) - wp.log(l)))
    ll = wp.max(l, lmin)
    e = 1.0 - ll
    ex = wp.exp(-e / ep)
    q = 1.0 / ll
    p0 = -sp * ((1.0 - ex) + eta * e + dd * e * e * q)
    d2 = sp * (ex / ep + eta + dd * (2.0 * e - e * e) * q * q)
    t = l - ll
    w = sp * (e - ep * (1.0 - ex) + 0.5 * eta * e * e + dd * (-e - 0.5 * e * e - wp.log(ll))) + p0 * t + 0.5 * d2 * t * t
    return wp.vec3(p0 + d2 * t, d2, w)


@wp.func
def bw(f: float):
    return wp.vec3(0.5 * (1.5 - f) * (1.5 - f), 0.75 - (f - 1.0) * (f - 1.0), 0.5 * (f - 0.5) * (f - 0.5))


@wp.kernel
def k_p2g(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.mat33), F: wp.array(dtype=wp.mat33),
          V0: wp.array(dtype=float), m: wp.array(dtype=float), inst: wp.array(dtype=wp.int32), mp: wp.array2d(dtype=float), cp: wp.array2d(dtype=float),
          hist: wp.array2d(dtype=wp.mat33), Sprev: wp.array(dtype=wp.mat33), wmax: wp.array(dtype=float), dec: wp.array(dtype=float),
          cf: wp.array(dtype=float), nt: int, h: float, dt: float, org: wp.array(dtype=wp.vec3i), nx: int, ny: int, nz: int,
          g: wp.array4d(dtype=wp.vec4), gc: wp.array4d(dtype=wp.vec4), gf: wp.array4d(dtype=float), msq: float, c2: wp.array(dtype=float),
          jrun: wp.array(dtype=float), madd: wp.array(dtype=float), sA: wp.array(dtype=float), sd: wp.array(dtype=wp.vec3), zf: float, tip: wp.vec3,
          ax: wp.vec3, rad: float, length: float, vs: wp.vec3, kA: float, fs: wp.array2d(dtype=wp.vec3), led: int, Pst: wp.array(dtype=wp.mat33),
          Pes: wp.array(dtype=wp.mat33), wel: wp.array(dtype=float), wka: wp.array(dtype=float), epen: wp.array(dtype=float), bad: wp.array(dtype=wp.int32),
          dip: float):
    p = wp.tid()
    ii = inst[p]
    Fp = F[p]
    U = wp.mat33()
    s = wp.vec3()
    Vm = wp.mat33()
    wp.svd3(Fp, U, s, Vm)
    J = wp.determinant(Fp)
    jrun[p] = wp.min(jrun[p], J)
    sp = mp[ii, 0]; ep = mp[ii, 1]; eta = mp[ii, 2]; dd = mp[ii, 3]; et = mp[ii, 4]; hh = mp[ii, 5]; lmin = mp[ii, 7]
    r0 = sf1(s[0], sp, ep, eta, dd, et, lmin)
    r1 = sf1(s[1], sp, ep, eta, dd, et, lmin)
    r2 = sf1(s[2], sp, ep, eta, dd, et, lmin)
    W = r0[2] + r1[2] + r2[2]
    kp = float(1.0)
    t0 = r0[1]; t1 = r1[1]; t2 = r2[1]
    if hh < 1.0:
        Wm = wmax[p]
        Wh = wp.max(W, 0.0)
        if Wh >= Wm or Wm <= 0.0:
            wmax[p] = Wh
        else:
            rr = Wh / Wm
            hs = mp[ii, 6]
            kp = 1.0 - (1.0 - hh) * (1.0 - wp.pow(rr, hs))
            if Wm > 1.0e-6 * sp:                                                                             # tangent for the step / mass scaling: the kappa(W) term,
                gq = (1.0 - hh) * hs * wp.pow(rr, hs - 1.0) / Wm                                          # skipped where W and Wmax are float32 noise (strain < 3e-4)
                t0 = kp * r0[1] + gq * r0[0] * r0[0]; t1 = kp * r1[1] + gq * r1[0] * r1[0]; t2 = kp * r2[1] + gq * r2[0] * r2[0]
            if Wh < 0.02 * Wm:
                wmax[p] = Wh
    Pe = U * wp.diag(wp.vec3(kp * r0[0], kp * r1[0], kp * r2[0])) * wp.transpose(Vm)
    cc = wp.max(s[0] * s[0] * t0, wp.max(s[1] * s[1] * t1, s[2] * s[2] * t2)) / mp[ii, 10]
    c2[p] = cc
    P = Pe
    if nt > 0:
        f0 = wp.vec3(Fp[0, 0], Fp[1, 0], Fp[2, 0]); f1 = wp.vec3(Fp[0, 1], Fp[1, 1], Fp[2, 1]); f2 = wp.vec3(Fp[0, 2], Fp[1, 2], Fp[2, 2])
        Cof = wp.matrix_from_cols(wp.cross(f1, f2), wp.cross(f2, f0), wp.cross(f0, f1))
        Se = (wp.transpose(Cof) * Pe) * (1.0 / wp.max(J, 0.1))
        dS = Se - Sprev[p]
        over = wp.mat33()
        for q in range(nt):
            hq = dec[q] * hist[p, q] + cf[q] * dS
            hist[p, q] = hq
            over = over + mp[ii, 8 + q] * (hq - Se)
        Sprev[p] = Se
        P = Pe + Fp * over
    if led == 1:
        Pst[p] = P
        Pes[p] = Pe
        wel[p] = V0[p] * W
        wka[p] = V0[p] * kp * W
    sc = float(1.0)
    if msq > 0.0:
        sc = wp.max(1.0, msq * cc)
    mi = m[p] * sc
    madd[p] = mi - m[p]
    xp = x[p]
    grav = wp.vec3(cp[ii, 5], cp[ii, 6], cp[ii, 7])
    mv = mi * v[p] + (m[p] * dt) * grav
    # ---- penalty contact (mode 2) at the particle's surface point
    cmf = int(cp[ii, 3]); cms = int(cp[ii, 4])
    xs = xp + Fp * sd[p]
    a = sA[p]
    nf = wp.vec3()
    capf = float(0.0)
    ncs = wp.vec3()
    caps = float(0.0)
    ep_ = float(0.0)
    if cmf == 2:
        pen = zf - xs[2]
        if pen > 0.0:
            fn = kA * a * pen
            nf = wp.vec3(0.0, 0.0, fn)
            capf = fn
            ep_ = 0.5 * fn * pen
            wp.atomic_add(fs, ii, 2, nf)
            wp.atomic_add(fs, ii, 3, wp.cross(xs, nf))
    if cms == 2:
        qv = xs - tip
        hq_ = wp.dot(qv, ax)
        if hq_ > 0.0 and hq_ < length:
            rv = qv - hq_ * ax
            d = wp.length(rv)
            if d < rad:
                pr = rad - d
                n = -ax
                pe = hq_
                muc = cp[ii, 1]
                cls = int(0)
                if pr < hq_ and d > 1.0e-9:
                    n = rv / d
                    pe = pr
                    muc = cp[ii, 2]
                    cls = int(1)
                fn = kA * a * pe
                ncs = fn * n
                caps = muc * fn
                ep_ = ep_ + 0.5 * fn * pe
                wp.atomic_add(fs, ii, cls, -ncs)
    if led == 1:
        epen[p] = ep_
    fcon = nf + ncs
    mv = mv + dt * fcon
    # ---- scatter
    xc = xp * (1.0 / h)
    bx = int(wp.floor(xc[0] - 0.5)); by = int(wp.floor(xc[1] - 0.5)); bz = int(wp.floor(xc[2] - 0.5))
    fx = xc - wp.vec3(float(bx), float(by), float(bz))
    o = org[ii]
    bi = bx - o[0]; bj = by - o[1]; bk = bz - o[2]
    if bi < 0 or bj < 0 or bk < 0 or bi + 2 >= nx or bj + 2 >= ny or bk + 2 >= nz:
        bad[0] = 1
        return
    wx = bw(fx[0]); wy = bw(fx[1]); wz = bw(fx[2])
    A = mi * C[p] - (dt * V0[p] * 4.0 / (h * h)) * (P * wp.transpose(Fp)) + (dip * dt * 4.0 / (h * h)) * wp.outer(fcon, xs - xp)
    hasc = int(0)
    if capf > 0.0 or caps > 0.0 or wp.dot(ncs, ncs) > 0.0:
        hasc = 1
    for ia in range(3):
        for ib in range(3):
            for ic in range(3):
                w = wx[ia] * wy[ib] * wz[ic]
                dpos = (wp.vec3(float(ia), float(ib), float(ic)) - fx) * h
                mom = w * (mv + A * dpos)
                wp.atomic_add(g, ii, bi + ia, bj + ib, bk + ic, wp.vec4(mom[0], mom[1], mom[2], w * mi))
                if hasc == 1:
                    wp.atomic_add(gf, ii, bi + ia, bj + ib, bk + ic, w * capf)
                    wp.atomic_add(gc, ii, bi + ia, bj + ib, bk + ic, wp.vec4(w * ncs[0], w * ncs[1], w * ncs[2], w * caps))


@wp.kernel
def k_grid(g: wp.array4d(dtype=wp.vec4), gc: wp.array4d(dtype=wp.vec4), gf: wp.array4d(dtype=float), cp: wp.array2d(dtype=float), h: float, dt: float,
           org: wp.array(dtype=wp.vec3i), damp: float, zf: float, tip: wp.vec3, ax: wp.vec3, rad: float, length: float, vs: wp.vec3,
           fs: wp.array2d(dtype=wp.vec3), lg: wp.array2d(dtype=float), lat1d: int, kdrag: float):
    ii, i, j, k = wp.tid()
    q = g[ii, i, j, k]
    mm = q[3]
    if mm <= 0.0:
        return
    vv = wp.vec3(q[0], q[1], q[2]) * ((1.0 - damp * dt) / mm)
    if kdrag > 0.0:
        vv = vv * (1.0 - dt * kdrag * wp.length(vv))
    if lat1d == 1:
        vv = wp.vec3(0.0, 0.0, vv[2])
    o = org[ii]
    xi = wp.vec3(float(i + o[0]), float(j + o[1]), float(k + o[2])) * h
    cmf = int(cp[ii, 3]); cms = int(cp[ii, 4])
    if cmf == 1:
        if xi[2] <= zf and vv[2] < 0.0:
            vn = vv[2]
            vt = wp.vec3(vv[0], vv[1], 0.0)
            sl = wp.length(vt)
            dv = wp.vec3(0.0, 0.0, -vn)
            if sl > 0.0:
                dv = dv - vt * (wp.min(cp[ii, 0] * (-vn), sl) / sl)
            dvt = wp.vec3(dv[0], dv[1], 0.0)
            wp.atomic_add(lg, ii, 0, mm * wp.length(dvt) * wp.length(vt + dvt))
            vv = vv + dv
            wp.atomic_add(fs, ii, 2, dv * (mm / dt))
            wp.atomic_add(fs, ii, 3, wp.cross(xi, wp.vec3(0.0, 0.0, dv[2])) * (mm / dt))
            wp.atomic_add(fs, ii, 4, wp.cross(xi, wp.vec3(dv[0], dv[1], 0.0)) * (mm / dt))
    elif cmf == 2:
        cap = gf[ii, i, j, k] * cp[ii, 0]
        if cap > 0.0:
            vt = wp.vec3(vv[0], vv[1], 0.0)
            sl = wp.length(vt)
            if sl > 0.0:
                dv = -vt * (wp.min(cap * dt / mm, sl) / sl)
                wp.atomic_add(lg, ii, 1, mm * wp.length(dv) * wp.length(vt + dv))
                vv = vv + dv
                wp.atomic_add(fs, ii, 2, dv * (mm / dt))
                wp.atomic_add(fs, ii, 4, wp.cross(xi, dv) * (mm / dt))
    if cms == 1:
        qv = xi - tip
        hq_ = wp.dot(qv, ax)
        if hq_ > 0.0 and hq_ < length:
            rv = qv - hq_ * ax
            d = wp.length(rv)
            if d < rad:
                n = -ax
                muc = cp[ii, 1]
                cls = int(0)
                if rad - d < hq_ and d > 1.0e-9:
                    n = rv / d
                    muc = cp[ii, 2]
                    cls = int(1)
                vr = vv - vs
                vn = wp.dot(vr, n)
                if vn < 0.0:
                    vt = vr - vn * n
                    sl = wp.length(vt)
                    dv = -vn * n
                    if sl > 0.0:
                        dv = dv - vt * (wp.min(muc * (-vn), sl) / sl)
                    dvt = dv + vn * n
                    wp.atomic_add(lg, ii, 2, mm * wp.length(dvt) * wp.length(vt + dvt))
                    vv = vv + dv
                    wp.atomic_add(fs, ii, cls, -dv * (mm / dt))
    elif cms == 2:
        qc = gc[ii, i, j, k]
        if qc[3] > 0.0:
            nv = wp.vec3(qc[0], qc[1], qc[2])
            nl = wp.length(nv)
            if nl > 0.0:
                n = nv / nl
                vr = vv - vs
                vt = vr - wp.dot(vr, n) * n
                sl = wp.length(vt)
                if sl > 0.0:
                    dv = -vt * (wp.min(qc[3] * dt / mm, sl) / sl)
                    wp.atomic_add(lg, ii, 3, mm * wp.length(dv) * wp.length(vt + dv))
                    vv = vv + dv
                    wp.atomic_add(fs, ii, 0, -dv * (mm / dt))
    g[ii, i, j, k] = wp.vec4(vv[0], vv[1], vv[2], mm)


@wp.kernel
def k_g2p(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.mat33), F: wp.array(dtype=wp.mat33), inst: wp.array(dtype=wp.int32),
          h: float, dt: float, org: wp.array(dtype=wp.vec3i), nx: int, ny: int, nz: int, g: wp.array4d(dtype=wp.vec4), led: int,
          Pst: wp.array(dtype=wp.mat33), Pes: wp.array(dtype=wp.mat33), V0: wp.array(dtype=float), wint: wp.array(dtype=float), wred: wp.array(dtype=float)):
    p = wp.tid()
    ii = inst[p]
    xp = x[p]
    xc = xp * (1.0 / h)
    bx = int(wp.floor(xc[0] - 0.5)); by = int(wp.floor(xc[1] - 0.5)); bz = int(wp.floor(xc[2] - 0.5))
    fx = xc - wp.vec3(float(bx), float(by), float(bz))
    o = org[ii]
    bi = bx - o[0]; bj = by - o[1]; bk = bz - o[2]
    if bi < 0 or bj < 0 or bk < 0 or bi + 2 >= nx or bj + 2 >= ny or bk + 2 >= nz:
        return
    wx = bw(fx[0]); wy = bw(fx[1]); wz = bw(fx[2])
    vn = wp.vec3()
    B = wp.mat33()
    for ia in range(3):
        for ib in range(3):
            for ic in range(3):
                w = wx[ia] * wy[ib] * wz[ic]
                q = g[ii, bi + ia, bj + ib, bk + ic]
                gv = wp.vec3(q[0], q[1], q[2])
                vn = vn + w * gv
                B = B + wp.outer(w * gv, wp.vec3(float(ia), float(ib), float(ic)) - fx)
    Cn = B * (4.0 / h)
    v[p] = vn
    C[p] = Cn
    A = Cn * dt
    Fo = F[p]
    Fn = Fo + (A + 0.5 * (A * A)) * Fo
    if led == 1:
        dF = Fn - Fo
        wint[p] = wint[p] + V0[p] * wp.ddot(Pst[p], dF)
        wred[p] = wred[p] + V0[p] * wp.ddot(Pes[p], dF)
    F[p] = Fn
    x[p] = xp + vn * dt


@wp.kernel
def k_nbr(x: wp.array(dtype=wp.vec3), nb: wp.array2d(dtype=wp.int32), dmax: wp.array(dtype=float)):
    p = wp.tid()
    d = float(0.0)
    for a in range(3):
        q = nb[p, a]
        if q >= 0:
            d = wp.max(d, wp.length(x[p] - x[q]))
    dmax[p] = d


@wp.kernel
def k_gridv(g: wp.array4d(dtype=wp.vec4), V: wp.array2d(dtype=wp.vec3), W: wp.array2d(dtype=wp.vec3), h: float, org: wp.array(dtype=wp.vec3i)):
    """Prescribed velocity field v = V[ii, 0] + L (x - 0), rows of L in V[ii, 1..3] (M0.2 shear test); W unused."""
    ii, i, j, k = wp.tid()
    q = g[ii, i, j, k]
    if q[3] <= 0.0:
        return
    o = org[ii]
    xi = wp.vec3(float(i + o[0]), float(j + o[1]), float(k + o[2])) * h
    vv = V[ii, 0] + wp.vec3(wp.dot(V[ii, 1], xi), wp.dot(V[ii, 2], xi), wp.dot(V[ii, 3], xi))
    g[ii, i, j, k] = wp.vec4(vv[0], vv[1], vv[2], q[3])


# ------------------------------------------------------------------------------------------------------------------------------ shape and sampling
def sdf_shape(q, H, r, p):
    """First-order distance of the p-norm rounded box (s5_runs.sbox_sdf; p = 2: circular rounding; r = 0: plain box)."""
    q = np.atleast_2d(q); H = np.asarray(H, float); a = np.abs(q) - (H - r); m = np.maximum(a, 0.0)
    if p == 2.0:
        return np.sqrt((m ** 2).sum(1)) + np.minimum(a.max(1), 0.0) - r
    n = (m ** p).sum(1) ** (1.0 / p); f = n + np.minimum(a.max(1), 0.0) - r
    g = np.ones(len(q)); k = n > 0
    g[k] = np.sqrt((m[k] ** (2 * (p - 1))).sum(1)) / n[k] ** (p - 1)
    return f / np.maximum(g, 1e-12)


def shape_volume(H, r, p, n=400):
    """Volume by the midpoint rule on n^3 points of one octant (inside test)."""
    H = np.asarray(H, float); u = (np.arange(n) + 0.5) / n; Y, Z = np.meshgrid(u * H[1], u * H[2], indexing="ij"); cnt = 0
    for xv in u * H[0]:
        P = np.c_[np.full(Y.size, xv), Y.ravel(), Z.ravel()]; cnt += int((sdf_shape(P, H, r, p) < 0).sum())
    return 8.0 * cnt / n ** 3 * H.prod()


def sample_shape(H, r, p, l0, fmin=0.25, nsub=5):
    """Lattice sampling (spacing l0, body frame, symmetric about the centre). A lattice cell cut by the surface gives a particle at the centroid
    of its inside part with that part's volume (nsub^3 sub-points); parts below fmin of a cell are merged into the nearest kept particle.
    Returns X, V, d0 (depth below the surface), N0 (outward normal), lattice index, neighbours (+x, +y, +z particle ids or -1)."""
    H = np.asarray(H, float); n = (np.ceil(2 * H / l0) + 2).astype(int); ax = [((np.arange(k) + 0.5) - k / 2.0) * l0 for k in n]
    I, J, K = np.meshgrid(np.arange(n[0]), np.arange(n[1]), np.arange(n[2]), indexing="ij"); idx = np.c_[I.ravel(), J.ravel(), K.ravel()]
    Xc = np.c_[ax[0][idx[:, 0]], ax[1][idx[:, 1]], ax[2][idx[:, 2]]]; s = sdf_shape(Xc, H, r, p); hd = 0.5 * math.sqrt(3.0) * l0 * 1.25
    frac = np.where(s < -hd, 1.0, 0.0); X = Xc.copy(); cut = np.where(np.abs(s) <= hd)[0]
    u = ((np.arange(nsub) + 0.5) / nsub - 0.5) * l0; A, B, Cc = np.meshgrid(u, u, u, indexing="ij"); sub = np.c_[A.ravel(), B.ravel(), Cc.ravel()]
    for c0 in range(0, len(cut), 20000):
        ix = cut[c0:c0 + 20000]; Pts = Xc[ix][:, None, :] + sub[None]; ins = (sdf_shape(Pts.reshape(-1, 3), H, r, p) < 0).reshape(len(ix), -1)
        f = ins.mean(1); frac[ix] = f; cen = (Pts * ins[..., None]).sum(1) / np.maximum(ins.sum(1), 1)[:, None]; X[ix] = np.where(f[:, None] > 0, cen, Xc[ix])
    keep = frac >= fmin; small = (frac > 0) & ~keep; V = frac * l0 ** 3
    gid = -np.ones(n, int); kid = np.where(keep)[0]; gid[idx[kid, 0], idx[kid, 1], idx[kid, 2]] = np.arange(len(kid))
    Xk = X[kid].copy(); Vk = V[kid].copy(); M1 = Xk * Vk[:, None]
    if small.any():
        from scipy.spatial import cKDTree
        _, j = cKDTree(Xc[kid]).query(X[small]); np.add.at(Vk, j, V[small]); np.add.at(M1, j, X[small] * V[small][:, None]); Xk = M1 / Vk[:, None]
    e = 1e-5; d0 = -sdf_shape(Xk, H, r, p); N0 = np.zeros_like(Xk)
    for a in range(3):
        dv = np.zeros(3); dv[a] = e; N0[:, a] = (sdf_shape(Xk + dv, H, r, p) - sdf_shape(Xk - dv, H, r, p)) / (2 * e)
    N0 /= np.maximum(np.linalg.norm(N0, axis=1, keepdims=True), 1e-12)
    ik = idx[kid]; nb = -np.ones((len(kid), 3), np.int32)
    for a in range(3):
        j = ik.copy(); j[:, a] += 1; ok = j[:, a] < n[a]; nb[ok, a] = gid[j[ok, 0], j[ok, 1], j[ok, 2]]
    return dict(X=Xk, V=Vk, d0=np.maximum(d0, 0.0), N0=N0, nb=nb, l0=l0)


def make_parts(S, R0=np.eye(3), t0=np.zeros(3), n_inst=1, band=2.0):
    """World particles of n_inst copies of a sampled shape S placed at (R0, t0). Outer band (depth d0 < 2 l0): offset d0 N0 to the surface point and
    area V (1 - d0 / (2 l0)) / l0 (a linear depth weight that integrates to 1, so the areas sum to the surface area whatever the lattice alignment)."""
    l0 = S["l0"]; X = S["X"] @ np.asarray(R0, float).T + np.asarray(t0, float); N = len(X); bd = band * l0; surf = S["d0"] < bd
    sA = np.where(surf, 2.0 * S["V"] * (1.0 - S["d0"] / bd) / bd, S["V"] ** (2.0 / 3.0)); sd = np.where(surf[:, None], (S["d0"][:, None] * S["N0"]) @ np.asarray(R0, float).T, 0.0)
    nb = np.concatenate([np.where(S["nb"] >= 0, S["nb"] + k * N, -1) for k in range(n_inst)])
    return dict(x=np.tile(X, (n_inst, 1)), V0=np.tile(S["V"], n_inst), inst=np.repeat(np.arange(n_inst), N).astype(np.int32), sA=np.tile(sA, n_inst),
                sd=np.tile(sd, (n_inst, 1)), nb=nb.astype(np.int32), n1=N, Xb=S["X"], surf=surf, R0=np.asarray(R0, float), t0=np.asarray(t0, float))


def law1_np(l, sp, ep, eta, dd, et, lmin=0.05):
    """(w', w'', w) of law 1 in float64 (reference for the tests)."""
    l = np.asarray(l, float); ll = np.maximum(np.minimum(l, 1.0), lmin); e = 1.0 - ll; ex = np.exp(-e / ep)
    p0 = -sp * ((1 - ex) + eta * e + dd * e * e / ll); d2 = sp * (ex / ep + eta + dd * (2 * e - e * e) / ll ** 2); t = np.minimum(l, 1.0) - ll
    wc = sp * (e - ep * (1 - ex) + 0.5 * eta * e * e + dd * (-e - 0.5 * e * e - np.log(ll))) + p0 * t + 0.5 * d2 * t * t
    lt = np.maximum(l, 1.0); pt = 0.5 * et * (lt - 1 / lt); dt_ = 0.5 * et * (1 + 1 / lt ** 2); wt = 0.5 * et * (0.5 * (lt * lt - 1) - np.log(lt))
    c = l < 1.0
    return np.where(c, p0 + d2 * t, pt), np.where(c, d2, dt_), np.where(c, wc, wt)


def mat_row(m, rho):
    """Material dict (sp, ep, eta, dd, rt, hh, hs, g1, g2) -> parameter row; E_t = rt E0, E0 = sp (1 / ep + eta)."""
    e0 = m["sp"] * (1.0 / m["ep"] + m.get("eta", 0.0))
    return [m["sp"], m["ep"], m.get("eta", 0.0), m.get("dd", 0.0), m.get("rt", 1.0) * e0, m.get("hh", 1.0), m.get("hs", 1.0), m.get("lmin", 0.05),
            m.get("g1", 0.0), m.get("g2", 0.0), rho]


class MPM:
    def __init__(self, h, parts, mats, cons, mass=0.140, taus=(0.003, 0.3), device=None, kA=1.2e8, ccfl=0.3, clim=0.65, ledger=True, rad=0.010,
                 length=0.19, pad=4, ext=None, mass_scaling=True, vmax=1.0):
        d = self.device = device or ("cuda:0" if wp.is_cuda_available() else "cpu"); self.h = float(h); self.n_inst = ni = len(mats); N = len(parts["x"])
        self.N = N; self.n1 = parts["n1"]; self.parts = parts; inst = parts["inst"]; self.idx = [np.where(inst == k)[0] for k in range(ni)]
        masses = np.broadcast_to(np.asarray(mass, float), (ni,)); self.rho = np.array([masses[k] / parts["V0"][self.idx[k]].sum() for k in range(ni)])
        self.m_np = (self.rho[inst] * parts["V0"]); self.mats = mats; self.cons = cons
        mrow = np.array([mat_row(mats[k], self.rho[k]) for k in range(ni)], np.float32)
        crow = np.array([[c.get("mu_f", 0.0), c.get("mu_end", 0.0), c.get("mu_side", 0.0), c.get("cmf", 0), c.get("cms", 0)] + list(c.get("g", (0.0, 0.0, -9.81))) for c in cons], np.float32)
        self.c0 = float(np.sqrt(np.maximum(mrow[:, PET], mrow[:, PSP] * (1.0 / mrow[:, PEP] + mrow[:, PETA])) / self.rho).max())
        self.ccfl = ccfl; self.clim = clim; self.dt0 = ccfl * self.h / self.c0; self.ms = mass_scaling; self.vmax = vmax
        g1 = mrow[:, PG1].max(); g2 = mrow[:, PG2].max(); self.nt = 2 if g2 > 0 else (1 if g1 > 0 else 0); self.taus = list(taus)
        f32 = lambda a, t: wp.array(np.asarray(a, np.float32), dtype=t, device=d)
        self.x = f32(parts["x"], wp.vec3); self.v = wp.zeros(N, dtype=wp.vec3, device=d); self.C = wp.zeros(N, dtype=wp.mat33, device=d)
        self.F = f32(np.tile(np.eye(3), (N, 1, 1)), wp.mat33); self.V0 = f32(parts["V0"], float); self.m = f32(self.m_np, float)
        self.inst = wp.array(inst, dtype=wp.int32, device=d); self.mp = wp.array(mrow, dtype=float, device=d); self.cp = wp.array(crow, dtype=float, device=d)
        self.hist = wp.zeros((N, max(self.nt, 1)), dtype=wp.mat33, device=d); self.Sprev = wp.zeros(N, dtype=wp.mat33, device=d)
        self.wmax = wp.zeros(N, dtype=float, device=d); self.c2 = wp.zeros(N, dtype=float, device=d); self.jrun = f32(np.full(N, 1e9), float)
        self.madd = wp.zeros(N, dtype=float, device=d); self.sA = f32(parts["sA"], float); self.sd = f32(parts["sd"], wp.vec3)
        self.fs = wp.zeros((ni, 5), dtype=wp.vec3, device=d); self.lg = wp.zeros((ni, 4), dtype=float, device=d); self.bad = wp.zeros(1, dtype=wp.int32, device=d)
        self.led = 1 if ledger else 0; nl = N if ledger else 1
        self.Pst = wp.zeros(nl, dtype=wp.mat33, device=d); self.Pes = wp.zeros(nl, dtype=wp.mat33, device=d); self.wel = wp.zeros(nl, dtype=float, device=d)
        self.wka = wp.zeros(nl, dtype=float, device=d); self.epen = wp.zeros(nl, dtype=float, device=d); self.wint = wp.zeros(nl, dtype=float, device=d)
        self.wred = wp.zeros(nl, dtype=float, device=d)
        self.nb = wp.array(parts["nb"], dtype=wp.int32, device=d) if "nb" in parts else None; self.dmax = wp.zeros(N, dtype=float, device=d)
        X = parts["x"]; e = (X.max(0) - X.min(0)) if ext is None else np.asarray(ext, float); self.pad = pad
        self.dims = tuple(int(math.ceil(e[a] / self.h)) + 2 * pad + 4 for a in range(3))
        self.g = wp.zeros((ni,) + self.dims, dtype=wp.vec4, device=d); self.org = wp.zeros(ni, dtype=wp.vec3i, device=d)
        self.useB = any(int(c.get("cmf", 0)) == 2 or int(c.get("cms", 0)) == 2 for c in cons); gd = (ni,) + self.dims if self.useB else (1, 1, 1, 1)
        self.gc = wp.zeros(gd, dtype=wp.vec4, device=d); self.gf = wp.zeros(gd, dtype=float, device=d)
        self.kA = kA; self.rad = rad; self.length = length; self.zf = 0.0; self.dt = 0.0; self.nstep = 0; self.t = 0.0; self.set_dt(self.dt0)
        self.rewindow(X); self.Vfield = None; self.fs_acc = np.zeros((ni, 5, 3)); self.lat1d = 0; self.kdrag = 0.0; self.dip = 1.0; self.lg_acc = np.zeros((ni, 4)); self.t_acc = 0.0
        self.work_stick = np.zeros(ni); self.mscale_max = 0.0

    def set_dt(self, dt):
        if dt == self.dt:
            return
        self.dt = float(dt); d = self.device; ts = self.taus[:self.nt]
        self.dec = wp.array([math.exp(-dt / t) for t in ts] or [0.0], dtype=float, device=d)
        self.cf = wp.array([(1.0 - math.exp(-dt / t)) / (dt / t) for t in ts] or [0.0], dtype=float, device=d)
        self.msq = (dt / (self.clim * self.h)) ** 2 if self.ms else 0.0
        self.nwin = max(1, int(1.5 * self.h / (self.vmax * dt)))

    def rewindow(self, X=None):
        X = self.x.numpy() if X is None else X; o = np.zeros((self.n_inst, 3), np.int32)
        for k, ix in enumerate(self.idx):
            lo = np.floor(X[ix].min(0) / self.h - 0.5).astype(int); hi = np.floor(X[ix].max(0) / self.h - 0.5).astype(int) + 2; need = hi - lo + 1
            if not np.isfinite(X[ix]).all() or (need + 2 > np.array(self.dims)).any():
                raise FloatingPointError(f"instance {k}: particles left the grid window (need {need.tolist()}, have {self.dims})")
            o[k] = lo - (np.array(self.dims) - need) // 2
        self.org.assign(wp.array(o, dtype=wp.vec3i, device=self.device)); self.org_np = o

    def step(self, tip, ax, vs, damp=0.0):
        d = self.device; nx, ny, nz = self.dims; self.g.zero_(); self.org_last = self.org_np
        if self.useB:
            self.gc.zero_(); self.gf.zero_()
        tp = wp.vec3(*[float(u) for u in tip]); axv = wp.vec3(*[float(u) for u in ax]); vsv = wp.vec3(*[float(u) for u in vs])
        wp.launch(k_p2g, dim=self.N, inputs=[self.x, self.v, self.C, self.F, self.V0, self.m, self.inst, self.mp, self.cp, self.hist, self.Sprev, self.wmax,
                                             self.dec, self.cf, self.nt, self.h, self.dt, self.org, nx, ny, nz, self.g, self.gc, self.gf, self.msq, self.c2,
                                             self.jrun, self.madd, self.sA, self.sd, self.zf, tp, axv, self.rad, self.length, vsv, self.kA, self.fs, self.led,
                                             self.Pst, self.Pes, self.wel, self.wka, self.epen, self.bad, float(self.dip)], device=d)
        if self.Vfield is not None:
            wp.launch(k_gridv, dim=(self.n_inst,) + self.dims, inputs=[self.g, self.Vfield, self.Vfield, self.h, self.org], device=d)
        else:
            wp.launch(k_grid, dim=(self.n_inst,) + self.dims, inputs=[self.g, self.gc, self.gf, self.cp, self.h, self.dt, self.org, float(damp), self.zf, tp, axv,
                                                                    self.rad, self.length, vsv, self.fs, self.lg, self.lat1d, float(self.kdrag)], device=d)
        wp.launch(k_g2p, dim=self.N, inputs=[self.x, self.v, self.C, self.F, self.inst, self.h, self.dt, self.org, nx, ny, nz, self.g, self.led, self.Pst,
                                             self.Pes, self.V0, self.wint, self.wred], device=d)
        self.nstep += 1; self.t += self.dt

    def flush(self, vs):
        """Move the force accumulators of the steps since the last flush into time integrals (impulses, work of the stick)."""
        f = self.fs.numpy().astype(float) * self.dt; self.fs.zero_(); self.fs_acc += f; self.lg_acc += self.lg.numpy().astype(float); self.lg.zero_()
        self.work_stick += -(f[:, 0] + f[:, 1]) @ np.asarray(vs, float)

    def advance(self, T, tip0=(0, 0, 10.0), tip1=None, ax0=(0, 0, 1.0), ax1=None, damp=0.0, adapt=False, n_ad=20):
        """Integrate T seconds. Stick: tip moves linearly tip0 -> tip1, axis interpolated. adapt: step from the current largest wave speed."""
        tip0 = np.asarray(tip0, float); tip1 = tip0 if tip1 is None else np.asarray(tip1, float); ax0 = np.asarray(ax0, float)
        ax1 = ax0 if ax1 is None else np.asarray(ax1, float); vel = (tip1 - tip0) / T; t = 0.0; n0 = self.nstep
        while t < T * (1 - 1e-9):
            dta = self.dt0
            if adapt:
                cm = float(np.sqrt(max(self.c2.numpy().max(), 0.0))); dta = min(self.dt0, self.clim * self.h / max(cm, 1e-9))
            nrem = int(math.ceil((T - t) / dta - 1e-9)); self.set_dt((T - t) / nrem); nb = min(nrem, n_ad) if adapt else nrem
            for _ in range(nb):
                t += self.dt; w = min(t / T, 1.0); ax = (1 - w) * ax0 + w * ax1
                self.step((1 - w) * tip0 + w * tip1, ax / np.linalg.norm(ax), vel, damp)
                if self.nstep % self.nwin == 0:
                    self.flush(vel); self.rewindow()
            self.flush(vel)
        self.rewindow(); self.t_acc += T
        if int(self.bad.numpy()[0]):
            raise FloatingPointError("a particle left the grid window")
        return self.nstep - n0

    def take_forces(self):
        """Mean forces since the last call: (n_inst, 5, 3): 0 stick end, 1 stick side (forces on the stick); 2 floor force on the body;
        3, 4 torque about the origin of the floor's normal and tangential force on the body."""
        f = self.fs_acc / max(self.t_acc, 1e-30); self.fs_acc[:] = 0.0; self.t_acc = 0.0
        return f

    def grid_sums(self):
        """Mass, linear and angular momentum (about the origin) and kinetic energy on the grid of the last step, per instance."""
        G = self.g.numpy().astype(float); out = []
        for k in range(self.n_inst):
            q = G[k]; mm = q[..., 3]; nzr = mm > 0; ijk = np.argwhere(nzr); xi = (ijk + self.org_last[k]) * self.h; vv = q[nzr][:, :3]; mk = mm[nzr]
            out.append(dict(mass=mk.sum(), p=(mk[:, None] * vv).sum(0), L=(mk[:, None] * np.cross(xi, vv)).sum(0), ke=0.5 * (mk * (vv ** 2).sum(1)).sum()))
        return out

    def state(self, full=False):
        """Per-instance diagnostics (and resets of the per-frame minima)."""
        X = self.x.numpy().astype(float); J = self.jrun.numpy().copy(); self.jrun.fill_(1e9); ma = self.madd.numpy(); c2 = self.c2.numpy(); out = []
        gs = self.grid_sums()
        if self.led:
            wel = self.wel.numpy().astype(float); wka = self.wka.numpy().astype(float); ep = self.epen.numpy().astype(float)
            wi = self.wint.numpy().astype(float); wr = self.wred.numpy().astype(float)
        if self.nb is not None:
            wp.launch(k_nbr, dim=self.N, inputs=[self.x, self.nb, self.dmax], device=self.device); dm = self.dmax.numpy()
        for k, ix in enumerate(self.idx):
            m = self.m_np[ix]; c = (m[:, None] * X[ix]).sum(0) / m.sum(); Jk = J[ix]
            o = dict(com=c, jmin=float(Jk.min()), inv_vol=float(self.parts["V0"][ix][Jk <= 0].sum()), madd=float(ma[ix].sum() / m.sum()), cmax=float(np.sqrt(max(c2[ix].max(), 0.0))),
                     ke=gs[k]["ke"], p=gs[k]["p"], L=gs[k]["L"], gmass=gs[k]["mass"], lg=self.lg_acc[k].copy(), work_stick=float(self.work_stick[k]))
            if self.led:
                o.update(e_el=wel[ix].sum(), e_ka=wka[ix].sum(), e_pen=ep[ix].sum(), w_int=wi[ix].sum(), w_red=wr[ix].sum())
            if self.nb is not None:
                o.update(dmax=float(dm[ix].max()), n_frac=int((dm[ix] > self.h).sum()))
            if full:
                o["X"] = X[ix]
            out.append(o)
        return out

    def surface_points(self):
        """Surface points x_s = x + F sd of all particles (inner particles: their centres)."""
        return self.x.numpy().astype(float) + np.einsum("nij,nj->ni", self.F.numpy().astype(float), self.parts["sd"])

    def rigid_pose(self, X, k=0):
        """Kabsch pose (R, c) of instance k's particles X against the body-frame sample (s1_var.rigid)."""
        m = self.m_np[self.idx[k]]; Vr = self.parts["Xb"]; c = (m[:, None] * X).sum(0) / m.sum(); A = ((X - c) * m[:, None]).T @ (Vr - (m[:, None] * Vr).sum(0) / m.sum())
        U, _, Vt = np.linalg.svd(A); return U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt, c

    def anchor(self, Rt, pt):
        """s3_var.anchor_rz for every instance: yaw about the vertical through the centre of mass and horizontal shift to the fitted pose (Rt, pt);
        positions, velocities, affine matrices and deformation gradients are transformed, history variables kept."""
        X = self.x.numpy().astype(float); Vv = self.v.numpy().astype(float); Cc = self.C.numpy().astype(float); Ff = self.F.numpy().astype(float); ent = []
        for k, ix in enumerate(self.idx):
            Rs, c = self.rigid_pose(X[ix], k); dR = np.asarray(Rt) @ Rs.T; a = math.atan2(dR[1, 0], dR[0, 0]); m = self.m_np[ix]
            Rz = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]]); sh = np.asarray(pt)[:2] - c[:2]
            ke0 = 0.5 * (m * (Vv[ix] ** 2).sum(1)).sum(); X[ix] = (X[ix] - c) @ Rz.T + c; X[ix, :2] += sh; Vv[ix] = Vv[ix] @ Rz.T
            Ff[ix] = Rz @ Ff[ix]; Cc[ix] = Rz @ Cc[ix] @ Rz.T
            ent.append(dict(yaw_deg=math.degrees(a), shift_m=sh.tolist(), dKE_J=float(0.5 * (m * (Vv[ix] ** 2).sum(1)).sum() - ke0)))
        d = self.device; self.x.assign(wp.array(X.astype(np.float32), dtype=wp.vec3, device=d)); self.v.assign(wp.array(Vv.astype(np.float32), dtype=wp.vec3, device=d))
        self.C.assign(wp.array(Cc.astype(np.float32), dtype=wp.mat33, device=d)); self.F.assign(wp.array(Ff.astype(np.float32), dtype=wp.mat33, device=d)); self.rewindow(X)
        return ent

    def set_state(self, x=None, v=None, F=None, C=None):
        d = self.device
        for arr, val, t in ((self.x, x, wp.vec3), (self.v, v, wp.vec3), (self.F, F, wp.mat33), (self.C, C, wp.mat33)):
            if val is not None:
                arr.assign(wp.array(np.asarray(val, np.float32), dtype=t, device=d))
        if x is not None:
            self.rewindow(np.asarray(x, float))
