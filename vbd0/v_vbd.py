"""vbd0 implicit solver (Warp, float64): vertex block descent for the step model of vr.py (same formulas; vr.py is the numpy reference).
GPU kernels: coloured per-vertex 3x3 block solves (PSD-projected element Hessians), residual (element stage + vertex gather, deterministic order),
exact tangent-vector product (for Krylov solves: Newton rescue and the adjoint). History update and adjoint bookkeeping use vr.py on the host."""
import numpy as np, warp as wp, time
import vr

wp.config.quiet = True
wp.set_module_options({"enable_backward": False})


@wp.struct
class Mat:
    sp: wp.float64
    ep: wp.float64
    eta: wp.float64
    dd: wp.float64
    et: wp.float64
    lmin: wp.float64
    H: wp.float64
    s: wp.float64
    g: wp.float64
    cf: wp.float64


@wp.struct
class Con:
    kA: wp.float64
    zf: wp.float64
    rad: wp.float64
    length: wp.float64
    mu_s: wp.float64
    mu_f: wp.float64
    eps: wp.float64
    grav: wp.float64
    h: wp.float64
    damp: wp.float64
    tip: wp.vec3d
    ax: wp.vec3d
    vs: wp.vec3d
    tip1: wp.vec3d
    ax1: wp.vec3d
    fric: int


@wp.struct
class ES:
    U: wp.mat33d
    V: wp.mat33d
    w1: wp.vec3d
    w2: wp.vec3d
    ls: wp.vec3d
    la: wp.vec3d
    kap: wp.float64
    dkap: wp.float64
    al: wp.float64
    J: wp.float64
    P0: wp.mat33d
    Pe: wp.mat33d
    C: wp.mat33d
    P: wp.mat33d


@wp.func
def D(x: float):
    return wp.float64(x)


@wp.func
def sf(l: wp.float64, m: Mat):
    one = wp.float64(1.0)
    if l >= one:
        il = one / l
        return wp.vec3d(D(0.5) * m.et * (l - il), D(0.5) * m.et * (one + il * il), D(0.5) * m.et * (D(0.5) * (l * l - one) - wp.log(l)))
    ll = wp.max(l, m.lmin)
    e = one - ll
    ex = wp.exp(-e / m.ep)
    q = one / ll
    p0 = -m.sp * ((one - ex) + m.eta * e + m.dd * e * e * q)
    d2 = m.sp * (ex / m.ep + m.eta + m.dd * (D(2.0) * e - e * e) * q * q)
    t = l - ll
    w = m.sp * (e - m.ep * (one - ex) + D(0.5) * m.eta * e * e + m.dd * (-e - D(0.5) * e * e - wp.log(ll))) + p0 * t + D(0.5) * d2 * t * t
    return wp.vec3d(p0 + d2 * t, d2, w)


@wp.func
def pair_ls(si: wp.float64, sj: wp.float64, w1i: wp.float64, w1j: wp.float64, w2i: wp.float64, w2j: wp.float64):
    d = si - sj
    if wp.abs(d) > D(1.0e-7):
        return (w1i - w1j) / d
    return D(0.5) * (w2i + w2j)


@wp.func
def pair_la(si: wp.float64, sj: wp.float64, w1i: wp.float64, w1j: wp.float64):
    a = si + sj
    if wp.abs(a) <= D(1.0e-6):
        if a >= D(0.0):
            a = D(1.0e-6)
        else:
            a = D(-1.0e-6)
    return (w1i + w1j) / a


@wp.func
def elem_eval(F: wp.mat33d, B: wp.mat33d, Wm: wp.float64, m: Mat, al: wp.float64):
    E = ES()
    U = wp.mat33d()
    V = wp.mat33d()
    s = wp.vec3d()
    wp.svd3(F, U, s, V)
    r0 = sf(s[0], m)
    r1 = sf(s[1], m)
    r2 = sf(s[2], m)
    E.U = U
    E.V = V
    E.w1 = wp.vec3d(r0[0], r1[0], r2[0])
    E.w2 = wp.vec3d(r0[1], r1[1], r2[1])
    W = r0[2] + r1[2] + r2[2]
    E.ls = wp.vec3d(pair_ls(s[0], s[1], r0[0], r1[0], r0[1], r1[1]), pair_ls(s[0], s[2], r0[0], r2[0], r0[1], r2[1]), pair_ls(s[1], s[2], r1[0], r2[0], r1[1], r2[1]))
    E.la = wp.vec3d(pair_la(s[0], s[1], r0[0], r1[0]), pair_la(s[0], s[2], r0[0], r2[0]), pair_la(s[1], s[2], r1[0], r2[0]))
    kap = D(1.0)
    dkap = D(0.0)
    if W < Wm and Wm > D(0.0):
        r = wp.max(W / Wm, D(0.0))
        kap = D(1.0) - (D(1.0) - m.H) * (D(1.0) - wp.pow(r, m.s))
        dkap = (D(1.0) - m.H) * m.s * wp.pow(r, m.s - D(1.0)) / Wm
    E.kap = kap
    E.dkap = dkap
    E.P0 = U * wp.diag(E.w1) * wp.transpose(V)
    E.Pe = kap * E.P0
    f0 = wp.vec3d(F[0, 0], F[1, 0], F[2, 0])
    f1 = wp.vec3d(F[0, 1], F[1, 1], F[2, 1])
    f2 = wp.vec3d(F[0, 2], F[1, 2], F[2, 2])
    E.C = wp.matrix_from_cols(wp.cross(f1, f2), wp.cross(f2, f0), wp.cross(f0, f1))
    E.J = wp.dot(f0, wp.cross(f1, f2))
    E.al = al
    E.P = E.al * E.Pe + m.g * (F * B)
    return E


@wp.func
def tang0(E: ES, G: wp.mat33d, psd: int):
    M = wp.transpose(E.U) * G * E.V
    w2 = E.w2
    ls = E.ls
    la = E.la
    if psd == 1:
        z = D(0.0)
        w2 = wp.vec3d(wp.max(w2[0], z), wp.max(w2[1], z), wp.max(w2[2], z))
        ls = wp.vec3d(wp.max(ls[0], z), wp.max(ls[1], z), wp.max(ls[2], z))
        la = wp.vec3d(wp.max(la[0], z), wp.max(la[1], z), wp.max(la[2], z))
    h = D(0.5)
    a01 = M[0, 1] + M[1, 0]
    d01 = M[0, 1] - M[1, 0]
    a02 = M[0, 2] + M[2, 0]
    d02 = M[0, 2] - M[2, 0]
    a12 = M[1, 2] + M[2, 1]
    d12 = M[1, 2] - M[2, 1]
    Dm = wp.mat33d(w2[0] * M[0, 0], h * (ls[0] * a01 + la[0] * d01), h * (ls[1] * a02 + la[1] * d02),
                   h * (ls[0] * a01 - la[0] * d01), w2[1] * M[1, 1], h * (ls[2] * a12 + la[2] * d12),
                   h * (ls[1] * a02 - la[1] * d02), h * (ls[2] * a12 - la[2] * d12), w2[2] * M[2, 2])
    return E.U * Dm * wp.transpose(E.V)


@wp.func
def dP_exact(E: ES, G: wp.mat33d, B: wp.mat33d, m: Mat, tr: int):
    """Exact tangent of P at fixed history applied to G (tr = 1: transpose of the operator)."""
    out = E.al * (E.kap * tang0(E, G, 0) + (E.dkap * wp.ddot(E.P0, G)) * E.P0) + m.g * (G * B)
    if tr == 1:
        out = E.al * (E.kap * tang0(E, G, 0) + (E.dkap * wp.ddot(E.P0, G)) * E.P0) + m.g * (G * wp.transpose(B))
    return out


@wp.func
def bvec(Dmi: wp.mat33d, a: int):
    if a == 0:
        return -wp.vec3d(Dmi[0, 0] + Dmi[1, 0] + Dmi[2, 0], Dmi[0, 1] + Dmi[1, 1] + Dmi[2, 1], Dmi[0, 2] + Dmi[1, 2] + Dmi[2, 2])
    return wp.vec3d(Dmi[a - 1, 0], Dmi[a - 1, 1], Dmi[a - 1, 2])


@wp.func
def defgrad(x: wp.array(dtype=wp.vec3d), tets: wp.array2d(dtype=wp.int32), Dmi: wp.array(dtype=wp.mat33d), e: int):
    x0 = x[tets[e, 0]]
    return wp.matrix_from_cols(x[tets[e, 1]] - x0, x[tets[e, 2]] - x0, x[tets[e, 3]] - x0) * Dmi[e]


@wp.struct
class NodeOut:
    f: wp.vec3d          # contact + friction force on the node
    K: wp.mat33d         # d(-f)/dx (exact or PSD)
    fs: wp.vec3d         # stick part of f (normal + end-face friction)


@wp.func
def fric_term(u: wp.vec3d, c: wp.float64, eps: wp.float64, Pt: wp.mat33d, sec: int):
    """Smoothed Coulomb: returns (force, K); c = mu N. sec = 1: secant (majorising) stiffness c/|u| Pt in the slip range instead of the exact tangent."""
    y = wp.length(u)
    g = D(0.0)
    gpy = D(0.0)
    if y < eps:
        g = D(2.0) / eps - y / (eps * eps)
        if y > D(0.0):
            gpy = -D(1.0) / (eps * eps * y)
    else:
        g = D(1.0) / y
        if sec == 0:
            gpy = -D(1.0) / (y * y * y)
    return -(c * g) * u, c * (g * Pt + gpy * wp.outer(u, u))


@wp.func
def node_eval(x: wp.vec3d, x1: wp.vec3d, k: wp.float64, c: Con, psd: int):
    o = NodeOut()
    I = wp.identity(n=3, dtype=wp.float64)
    ez = wp.vec3d(D(0.0), D(0.0), D(1.0))
    pen = c.zf - x[2]
    if pen > D(0.0):
        o.f = o.f + (k * pen) * ez
        o.K = o.K + k * wp.outer(ez, ez)
    q = x - c.tip
    hh = wp.dot(q, c.ax)
    if hh > D(0.0) and hh < c.length:
        rv = q - hh * c.ax
        d = wp.length(rv)
        if d < c.rad:
            pr = c.rad - d
            if pr < hh and d > D(1.0e-9):
                rh = rv / d
                o.fs = o.fs + (k * pr) * rh
                o.K = o.K + k * wp.outer(rh, rh)
                if psd == 0:
                    o.K = o.K - (k * pr / d) * (I - wp.outer(c.ax, c.ax) - wp.outer(rh, rh))
            else:
                o.fs = o.fs - (k * hh) * c.ax
                o.K = o.K + k * wp.outer(c.ax, c.ax)
    if c.fric == 1:
        pen1 = c.zf - x1[2]
        if pen1 > D(0.0):
            Pt = I - wp.outer(ez, ez)
            ff, Kf = fric_term(Pt * (x - x1), c.mu_f * k * pen1, c.eps, Pt, psd)
            o.f = o.f + ff
            o.K = o.K + Kf
        q1 = x1 - c.tip1
        h1 = wp.dot(q1, c.ax1)
        if h1 > D(0.0) and h1 < c.length:
            rv1 = q1 - h1 * c.ax1
            d1 = wp.length(rv1)
            if d1 < c.rad and not (c.rad - d1 < h1 and d1 > D(1.0e-9)):
                Pt = I - wp.outer(c.ax1, c.ax1)
                ff, Kf = fric_term(Pt * (x - x1 - c.h * c.vs), c.mu_s * k * h1, c.eps, Pt, psd)
                o.fs = o.fs + ff
                o.K = o.K + Kf
    o.f = o.f + o.fs
    return o


@wp.func
def vert_gH(i: int, x: wp.array(dtype=wp.vec3d), x1: wp.array(dtype=wp.vec3d), x2: wp.array(dtype=wp.vec3d), tets: wp.array2d(dtype=wp.int32),
            Dmi: wp.array(dtype=wp.mat33d), vol: wp.array(dtype=wp.float64), mass: wp.array(dtype=wp.float64), area: wp.array(dtype=wp.float64),
            B: wp.array(dtype=wp.mat33d), Wm: wp.array(dtype=wp.float64), al: wp.array(dtype=wp.float64), vt_off: wp.array(dtype=wp.int32), vt_tet: wp.array(dtype=wp.int32),
            vt_loc: wp.array(dtype=wp.int32), m: Mat, c: Con):
    """Residual and PSD block of vertex i at the current positions."""
    h = c.h
    xi = x[i]
    mi = mass[i]
    g = mi * ((xi - D(2.0) * x1[i] + x2[i]) / (h * h) + c.damp * (xi - x1[i]) / h + wp.vec3d(D(0.0), D(0.0), c.grav))
    Hm = (mi * (D(1.0) / (h * h) + c.damp / h)) * wp.identity(n=3, dtype=wp.float64)
    no = node_eval(xi, x1[i], c.kA * area[i], c, 1)
    g = g - no.f
    Hm = Hm + no.K
    for t in range(vt_off[i], vt_off[i + 1]):
        e = vt_tet[t]
        b = bvec(Dmi[e], vt_loc[t])
        F = defgrad(x, tets, Dmi, e)
        E = elem_eval(F, B[e], Wm[e], m, al[e])
        g = g + vol[e] * (E.P * b)
        cv = wp.transpose(E.V) * b
        z = D(0.0)
        hf = D(0.5)
        Hr = wp.mat33d()
        for a in range(3):
            Hr[a, a] = wp.max(E.w2[a], z) * cv[a] * cv[a]
        # pairs (0,1), (0,2), (1,2): symmetric mode (e_i c_j + e_j c_i)/sqrt2 with ls, antisymmetric (e_i c_j - e_j c_i)/sqrt2 with la
        for p in range(3):
            ii = 0
            jj = 1
            if p == 1:
                jj = 2
            if p == 2:
                ii = 1
                jj = 2
            lsp = wp.max(E.ls[p], z)
            lap = wp.max(E.la[p], z)
            Hr[ii, ii] = Hr[ii, ii] + hf * (lsp + lap) * cv[jj] * cv[jj]
            Hr[jj, jj] = Hr[jj, jj] + hf * (lsp + lap) * cv[ii] * cv[ii]
            Hr[ii, jj] = Hr[ii, jj] + hf * (lsp - lap) * cv[ii] * cv[jj]
            Hr[jj, ii] = Hr[jj, ii] + hf * (lsp - lap) * cv[ii] * cv[jj]
        pb = E.P0 * b
        He = E.al * (E.kap * (E.U * Hr * wp.transpose(E.U)) + E.dkap * wp.outer(pb, pb))
        bb = wp.max(wp.dot(b, B[e] * b), z)
        Hm = Hm + vol[e] * (He + (m.g * bb) * wp.identity(n=3, dtype=wp.float64))
    return g, Hm


@wp.func
def fric_en(u: wp.vec3d, c: wp.float64, eps: wp.float64):
    y = wp.length(u)
    if y < eps:
        return c * (y * y / eps - y * y * y / (D(3.0) * eps * eps))
    return c * (y - eps / D(3.0))


@wp.func
def node_en(x: wp.vec3d, x1: wp.vec3d, k: wp.float64, c: Con):
    """Contact and friction potential of one node (same branches as node_eval)."""
    en = D(0.0)
    I = wp.identity(n=3, dtype=wp.float64)
    ez = wp.vec3d(D(0.0), D(0.0), D(1.0))
    pen = c.zf - x[2]
    if pen > D(0.0):
        en = en + D(0.5) * k * pen * pen
    q = x - c.tip
    hh = wp.dot(q, c.ax)
    if hh > D(0.0) and hh < c.length:
        d = wp.length(q - hh * c.ax)
        if d < c.rad:
            pe = wp.min(hh, c.rad - d)
            en = en + D(0.5) * k * pe * pe
    if c.fric == 1:
        pen1 = c.zf - x1[2]
        if pen1 > D(0.0):
            en = en + fric_en((I - wp.outer(ez, ez)) * (x - x1), c.mu_f * k * pen1, c.eps)
        q1 = x1 - c.tip1
        h1 = wp.dot(q1, c.ax1)
        if h1 > D(0.0) and h1 < c.length:
            d1 = wp.length(q1 - h1 * c.ax1)
            if d1 < c.rad and not (c.rad - d1 < h1 and d1 > D(1.0e-9)):
                en = en + fric_en((I - wp.outer(c.ax1, c.ax1)) * (x - x1 - c.h * c.vs), c.mu_s * k * h1, c.eps)
    return en


@wp.func
def vert_en(i: int, xi: wp.vec3d, x: wp.array(dtype=wp.vec3d), x1: wp.array(dtype=wp.vec3d), x2: wp.array(dtype=wp.vec3d), tets: wp.array2d(dtype=wp.int32),
            Dmi: wp.array(dtype=wp.mat33d), vol: wp.array(dtype=wp.float64), mass: wp.array(dtype=wp.float64), area: wp.array(dtype=wp.float64),
            B: wp.array(dtype=wp.mat33d), Wm: wp.array(dtype=wp.float64), al: wp.array(dtype=wp.float64), vt_off: wp.array(dtype=wp.int32), vt_tet: wp.array(dtype=wp.int32),
            vt_loc: wp.array(dtype=wp.int32), m: Mat, c: Con):
    """Incremental potential seen by vertex i placed at xi (neighbours at x). Exact for J >= 0.1."""
    h = c.h
    yv = D(2.0) * x1[i] - x2[i]
    en = mass[i] * (wp.length_sq(xi - yv) / (D(2.0) * h * h) + c.damp * wp.length_sq(xi - x1[i]) / (D(2.0) * h) + c.grav * xi[2]) + node_en(xi, x1[i], c.kA * area[i], c)
    for t in range(vt_off[i], vt_off[i + 1]):
        e = vt_tet[t]
        a = vt_loc[t]
        F = defgrad(x, tets, Dmi, e) + wp.outer(xi - x[i], bvec(Dmi[e], a))
        U = wp.mat33d()
        V = wp.mat33d()
        sg = wp.vec3d()
        wp.svd3(F, U, sg, V)
        W = sf(sg[0], m)[2] + sf(sg[1], m)[2] + sf(sg[2], m)[2]
        wm = Wm[e]
        Phi = W
        if wm > D(0.0):
            if W >= wm:
                Phi = W - wm + wm * (m.H + (D(1.0) - m.H) / (m.s + D(1.0)))
            else:
                Phi = m.H * W + (D(1.0) - m.H) * W * wp.pow(wp.max(W / wm, D(0.0)), m.s) / (m.s + D(1.0))
        en = en + vol[e] * (al[e] * Phi + D(0.5) * m.g * wp.ddot(F * B[e], F))
    return en


@wp.kernel
def k_vbd(verts: wp.array(dtype=wp.int32), x: wp.array(dtype=wp.vec3d), x1: wp.array(dtype=wp.vec3d), x2: wp.array(dtype=wp.vec3d),
          tets: wp.array2d(dtype=wp.int32), Dmi: wp.array(dtype=wp.mat33d), vol: wp.array(dtype=wp.float64), mass: wp.array(dtype=wp.float64),
          area: wp.array(dtype=wp.float64), B: wp.array(dtype=wp.mat33d), Wm: wp.array(dtype=wp.float64), al: wp.array(dtype=wp.float64), vt_off: wp.array(dtype=wp.int32),
          vt_tet: wp.array(dtype=wp.int32), vt_loc: wp.array(dtype=wp.int32), m: Mat, c: Con, relax: wp.float64, ls: int):
    i = verts[wp.tid()]
    g, Hm = vert_gH(i, x, x1, x2, tets, Dmi, vol, mass, area, B, Wm, al, vt_off, vt_tet, vt_loc, m, c)
    dx = -(wp.inverse(Hm) * g)
    dl = wp.length(dx)
    if dl > D(2.0e-3):                                                                                # step cap 2 mm
        dx = dx * (D(2.0e-3) / dl)
    xi = x[i]
    if ls == 0:
        x[i] = xi + relax * dx
        return
    e0 = vert_en(i, xi, x, x1, x2, tets, Dmi, vol, mass, area, B, Wm, al, vt_off, vt_tet, vt_loc, m, c)
    a = relax
    ok = int(0)
    for it in range(6):                                                                               # backtracking on the vertex potential
        if ok == 0:
            e1 = vert_en(i, xi + a * dx, x, x1, x2, tets, Dmi, vol, mass, area, B, Wm, al, vt_off, vt_tet, vt_loc, m, c)
            if e1 <= e0 + D(1.0e-13) * wp.abs(e0):
                ok = int(1)
            else:
                a = a * D(0.25)
    if ok == 1:
        x[i] = xi + a * dx


@wp.kernel
def k_blocks(x: wp.array(dtype=wp.vec3d), x1: wp.array(dtype=wp.vec3d), x2: wp.array(dtype=wp.vec3d),
             tets: wp.array2d(dtype=wp.int32), Dmi: wp.array(dtype=wp.mat33d), vol: wp.array(dtype=wp.float64), mass: wp.array(dtype=wp.float64),
             area: wp.array(dtype=wp.float64), B: wp.array(dtype=wp.mat33d), Wm: wp.array(dtype=wp.float64), al: wp.array(dtype=wp.float64), vt_off: wp.array(dtype=wp.int32),
             vt_tet: wp.array(dtype=wp.int32), vt_loc: wp.array(dtype=wp.int32), m: Mat, c: Con, R: wp.array(dtype=wp.vec3d), Hinv: wp.array(dtype=wp.mat33d)):
    i = wp.tid()
    g, Hm = vert_gH(i, x, x1, x2, tets, Dmi, vol, mass, area, B, Wm, al, vt_off, vt_tet, vt_loc, m, c)
    R[i] = g
    Hinv[i] = wp.inverse(Hm)


@wp.kernel
def k_elem_P(x: wp.array(dtype=wp.vec3d), tets: wp.array2d(dtype=wp.int32), Dmi: wp.array(dtype=wp.mat33d), B: wp.array(dtype=wp.mat33d),
             Wm: wp.array(dtype=wp.float64), al: wp.array(dtype=wp.float64), m: Mat, P: wp.array(dtype=wp.mat33d)):
    e = wp.tid()
    E = elem_eval(defgrad(x, tets, Dmi, e), B[e], Wm[e], m, al[e])
    P[e] = E.P


@wp.kernel
def k_res(x: wp.array(dtype=wp.vec3d), x1: wp.array(dtype=wp.vec3d), x2: wp.array(dtype=wp.vec3d), Dmi: wp.array(dtype=wp.mat33d),
          vol: wp.array(dtype=wp.float64), mass: wp.array(dtype=wp.float64), area: wp.array(dtype=wp.float64), vt_off: wp.array(dtype=wp.int32),
          vt_tet: wp.array(dtype=wp.int32), vt_loc: wp.array(dtype=wp.int32), c: Con, P: wp.array(dtype=wp.mat33d), R: wp.array(dtype=wp.vec3d),
          fel: wp.array(dtype=wp.vec3d), fs: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    h = c.h
    g = mass[i] * ((x[i] - D(2.0) * x1[i] + x2[i]) / (h * h) + c.damp * (x[i] - x1[i]) / h + wp.vec3d(D(0.0), D(0.0), c.grav))
    no = node_eval(x[i], x1[i], c.kA * area[i], c, 0)
    fe = wp.vec3d()
    for t in range(vt_off[i], vt_off[i + 1]):
        e = vt_tet[t]
        fe = fe - vol[e] * (P[e] * bvec(Dmi[e], vt_loc[t]))
    R[i] = g - no.f - fe
    fel[i] = fe
    fs[i] = no.fs


@wp.kernel
def k_elem_dP(x: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3d), tets: wp.array2d(dtype=wp.int32), Dmi: wp.array(dtype=wp.mat33d),
              B: wp.array(dtype=wp.mat33d), Wm: wp.array(dtype=wp.float64), al: wp.array(dtype=wp.float64), m: Mat, tr: int, dPm: wp.array(dtype=wp.mat33d)):
    e = wp.tid()
    E = elem_eval(defgrad(x, tets, Dmi, e), B[e], Wm[e], m, al[e])
    v0 = v[tets[e, 0]]
    L = wp.matrix_from_cols(v[tets[e, 1]] - v0, v[tets[e, 2]] - v0, v[tets[e, 3]] - v0) * Dmi[e]
    dPm[e] = dP_exact(E, L, B[e], m, tr)


@wp.kernel
def k_Kv(x: wp.array(dtype=wp.vec3d), x1: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3d), Dmi: wp.array(dtype=wp.mat33d),
         vol: wp.array(dtype=wp.float64), mass: wp.array(dtype=wp.float64), area: wp.array(dtype=wp.float64), vt_off: wp.array(dtype=wp.int32),
         vt_tet: wp.array(dtype=wp.int32), vt_loc: wp.array(dtype=wp.int32), c: Con, dPm: wp.array(dtype=wp.mat33d), nps: int, out: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    no = node_eval(x[i], x1[i], c.kA * area[i], c, nps)
    r = (mass[i] * (D(1.0) / (c.h * c.h) + c.damp / c.h)) * v[i] + no.K * v[i]
    for t in range(vt_off[i], vt_off[i + 1]):
        e = vt_tet[t]
        r = r + vol[e] * (dPm[e] * bvec(Dmi[e], vt_loc[t]))
    out[i] = r


@wp.kernel
def k_en_elem(x: wp.array(dtype=wp.vec3d), tets: wp.array2d(dtype=wp.int32), Dmi: wp.array(dtype=wp.mat33d), vol: wp.array(dtype=wp.float64),
              B: wp.array(dtype=wp.mat33d), Wm: wp.array(dtype=wp.float64), al: wp.array(dtype=wp.float64), m: Mat, en: wp.array(dtype=wp.float64)):
    e = wp.tid()
    F = defgrad(x, tets, Dmi, e)
    U = wp.mat33d()
    V = wp.mat33d()
    sg = wp.vec3d()
    wp.svd3(F, U, sg, V)
    W = sf(sg[0], m)[2] + sf(sg[1], m)[2] + sf(sg[2], m)[2]
    wm = Wm[e]
    Phi = W
    if wm > D(0.0):
        if W >= wm:
            Phi = W - wm + wm * (m.H + (D(1.0) - m.H) / (m.s + D(1.0)))
        else:
            Phi = m.H * W + (D(1.0) - m.H) * W * wp.pow(wp.max(W / wm, D(0.0)), m.s) / (m.s + D(1.0))
    en[e] = vol[e] * (al[e] * Phi + D(0.5) * m.g * wp.ddot(F * B[e], F))


@wp.kernel
def k_en_node(x: wp.array(dtype=wp.vec3d), x1: wp.array(dtype=wp.vec3d), x2: wp.array(dtype=wp.vec3d), mass: wp.array(dtype=wp.float64),
              area: wp.array(dtype=wp.float64), c: Con, en: wp.array(dtype=wp.float64)):
    i = wp.tid()
    h = c.h
    yv = D(2.0) * x1[i] - x2[i]
    en[i] = mass[i] * (wp.length_sq(x[i] - yv) / (D(2.0) * h * h) + c.damp * wp.length_sq(x[i] - x1[i]) / (D(2.0) * h) + c.grav * x[i][2]) + node_en(x[i], x1[i], c.kA * area[i], c)


@wp.kernel
def k_nodeK(x: wp.array(dtype=wp.vec3d), x1: wp.array(dtype=wp.vec3d), area: wp.array(dtype=wp.float64), c: Con, Kn: wp.array(dtype=wp.mat33d)):
    i = wp.tid()
    no = node_eval(x[i], x1[i], c.kA * area[i], c, 1)
    Kn[i] = no.K


def colouring(T, n):
    """Greedy vertex colouring of the tet-mesh graph (largest degree first)."""
    nb = [set() for _ in range(n)]
    for t in T:
        for a in t:
            nb[a].update(t)
    col = -np.ones(n, int)
    for i in sorted(range(n), key=lambda j: -len(nb[j])):
        used = {col[j] for j in nb[i] if col[j] >= 0}; c = 0
        while c in used:
            c += 1
        col[i] = c
    return [np.where(col == c)[0].astype(np.int32) for c in range(col.max() + 1)]


class WSim:
    """GPU side of one problem (vr.Problem pb) at parameters th."""

    def __init__(self, pb, device=None):
        self.pb = pb; self.d = device or wp.get_preferred_device(); T = pb.T; n = len(pb.V); self.n = n; self.ne = len(T)
        order = np.argsort(T.ravel(), kind="stable"); cnt = np.bincount(T.ravel(), minlength=n); off = np.concatenate([[0], np.cumsum(cnt)])
        f64 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.float64), dtype=wp.float64, device=self.d); i32 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.int32), dtype=wp.int32, device=self.d)
        self.f64 = f64; self.tets = wp.array(T.astype(np.int32), dtype=wp.int32, device=self.d)
        self.vt_off = i32(off); self.vt_tet = i32(order // 4); self.vt_loc = i32(order % 4)
        self.colours = [i32(c) for c in colouring(T, n)]; self.ncol = len(self.colours)
        v3 = lambda: wp.zeros(n, dtype=wp.vec3d, device=self.d); self.v3 = v3
        self.x = v3(); self.x1 = v3(); self.x2 = v3(); self.R = v3(); self.fel = v3(); self.fs = v3(); self.vin = v3(); self.vout = v3()
        self.B = wp.zeros(self.ne, dtype=wp.mat33d, device=self.d); self.Wm = wp.zeros(self.ne, dtype=wp.float64, device=self.d); self.al = wp.zeros(self.ne, dtype=wp.float64, device=self.d)
        self.P = wp.zeros(self.ne, dtype=wp.mat33d, device=self.d); self.dPm = wp.zeros(self.ne, dtype=wp.mat33d, device=self.d)
        self.Hinv = wp.zeros(n, dtype=wp.mat33d, device=self.d); self.stats = dict(sweeps=[], newton=[], res=[])

    def set_theta(self, th):
        self.th = dict(th); self.bld = self.pb.build(th); G, mat, cp, X0 = self.bld; self.G = G
        self.Dmi = wp.array(G["Dmi"], dtype=wp.mat33d, device=self.d); self.vol = self.f64(G["vol"]); self.mass = self.f64(G["m"]); self.area = self.f64(G["area"])
        h = self.pb.h; dec = np.exp(-h / mat["tau"]); m = Mat(); m.sp = mat["sp"]; m.ep = mat["ep"]; m.eta = mat["eta"]; m.dd = mat["dd"]
        m.et = mat["rt"] * mat["sp"] * (1.0 / mat["ep"] + mat["eta"]); m.lmin = mat["lmin"]; m.H = mat["H"]; m.s = mat["s"]; m.g = mat["g1"]; m.cf = (1.0 - dec) / (h / mat["tau"])
        self.mat = m; self.cp = cp; self.gref = float(np.linalg.norm(G["m"] * cp["grav"])); return X0

    def con(self, k):
        pb, th, cp = self.pb, self.th, self.cp; tp, ax, vs, damp = pb.pose(k, th); tp1, ax1, _, _ = pb.pose(k - 1, th); c = Con()
        c.kA = cp["kA"]; c.zf = cp["zf"]; c.rad = cp["rad"]; c.length = cp["length"]; c.mu_s = cp["mu_s"]; c.mu_f = cp["mu_f"]; c.eps = cp["eps_v"] * pb.h
        c.grav = cp["grav"]; c.h = pb.h; c.damp = damp; c.tip = wp.vec3d(*tp); c.ax = wp.vec3d(*ax); c.vs = wp.vec3d(*vs); c.tip1 = wp.vec3d(*tp1); c.ax1 = wp.vec3d(*ax1)
        c.fric = 1 if k > 1 else 0; return c

    def load(self, x, x1, x2, B, Wm):
        for a, v in ((self.x, x), (self.x1, x1), (self.x2, x2)):
            a.assign(wp.array(np.ascontiguousarray(v), dtype=wp.vec3d, device=self.d))
        self.B.assign(wp.array(np.ascontiguousarray(B), dtype=wp.mat33d, device=self.d)); self.Wm.assign(wp.array(np.ascontiguousarray(Wm), dtype=wp.float64, device=self.d))
        self.rJ = vr.rJ_of(np.asarray(x1), self.G)[0]; self.al.assign(wp.array(1.0 + self.mat.g * (self.mat.cf - 1.0) * self.rJ, dtype=wp.float64, device=self.d))    # lagged clamp factor

    def residual(self, c):
        """Residual at self.x: returns (|R|, reference norm)."""
        wp.launch(k_elem_P, dim=self.ne, inputs=[self.x, self.tets, self.Dmi, self.B, self.Wm, self.al, self.mat, self.P], device=self.d)
        wp.launch(k_res, dim=self.n, inputs=[self.x, self.x1, self.x2, self.Dmi, self.vol, self.mass, self.area, self.vt_off, self.vt_tet, self.vt_loc, c, self.P,
                                             self.R, self.fel, self.fs], device=self.d)
        R = self.R.numpy().copy(); return float(np.linalg.norm(R)), self.gref + float(np.linalg.norm(self.fel.numpy()))

    def sweep(self, c, relax=1.0, ls=1):
        for col in self.colours:
            wp.launch(k_vbd, dim=len(col), inputs=[col, self.x, self.x1, self.x2, self.tets, self.Dmi, self.vol, self.mass, self.area, self.B, self.Wm,
                                                   self.al, self.vt_off, self.vt_tet, self.vt_loc, self.mat, c, wp.float64(relax), ls], device=self.d)

    def Kv(self, c, v, tr=0, nps=0):
        """Exact tangent (or its transpose) at self.x applied to the node field v (numpy in, numpy out)."""
        self.vin.assign(wp.array(np.ascontiguousarray(v.reshape(-1, 3)), dtype=wp.vec3d, device=self.d))
        wp.launch(k_elem_dP, dim=self.ne, inputs=[self.x, self.vin, self.tets, self.Dmi, self.B, self.Wm, self.al, self.mat, tr, self.dPm], device=self.d)
        wp.launch(k_Kv, dim=self.n, inputs=[self.x, self.x1, self.vin, self.Dmi, self.vol, self.mass, self.area, self.vt_off, self.vt_tet, self.vt_loc, c, self.dPm,
                                            nps, self.vout], device=self.d)
        return self.vout.numpy().copy()

    def blocks(self, c):
        wp.launch(k_blocks, dim=self.n, inputs=[self.x, self.x1, self.x2, self.tets, self.Dmi, self.vol, self.mass, self.area, self.B, self.Wm, self.al, self.vt_off, self.vt_tet,
                                                self.vt_loc, self.mat, c, self.R, self.Hinv], device=self.d)
        return self.Hinv.numpy().copy()

    def krylov(self, c, rhs, tr=0, tol=1e-10, maxiter=2000):
        """Solve K y = rhs (K exact tangent at self.x; tr = 1: K^T) with GMRES, block-Jacobi preconditioner from the PSD vertex blocks."""
        import scipy.sparse.linalg as spl
        Hi = self.blocks(c); n3 = 3 * self.n; cnt = [0]

        def mv(v):
            cnt[0] += 1; return self.Kv(c, v, tr).ravel()
        A = spl.LinearOperator((n3, n3), matvec=mv, dtype=np.float64)
        M = spl.LinearOperator((n3, n3), matvec=lambda v: np.einsum("nij,nj->ni", Hi, v.reshape(-1, 3)).ravel(), dtype=np.float64)
        y, info = spl.gmres(A, rhs.ravel(), M=M, rtol=tol, atol=0.0, restart=80, maxiter=maxiter // 80 + 1)
        return y.reshape(-1, 3), info, cnt[0]

    def energy(self, c):
        if not hasattr(self, "en_e"):
            self.en_e = wp.zeros(self.ne, dtype=wp.float64, device=self.d); self.en_n = wp.zeros(self.n, dtype=wp.float64, device=self.d); self.Kn = wp.zeros(self.n, dtype=wp.mat33d, device=self.d)
        wp.launch(k_en_elem, dim=self.ne, inputs=[self.x, self.tets, self.Dmi, self.vol, self.B, self.Wm, self.al, self.mat, self.en_e], device=self.d)
        wp.launch(k_en_node, dim=self.n, inputs=[self.x, self.x1, self.x2, self.mass, self.area, c, self.en_n], device=self.d)
        return float(self.en_e.numpy().sum() + self.en_n.numpy().sum())

    def setx(self, x):
        self.x.assign(wp.array(np.ascontiguousarray(x), dtype=wp.vec3d, device=self.d))

    def factor(self, c):
        """Sparse LU of the assembled PSD tangent at self.x (host): preconditioner for the Krylov solves, kept until it stops working."""
        import scipy.sparse as sps, scipy.sparse.linalg as spl
        self.energy(c); wp.launch(k_nodeK, dim=self.n, inputs=[self.x, self.x1, self.area, c, self.Kn], device=self.d)
        G, mat = self.bld[0], self.bld[1]; E = vr.elem(self.x.numpy().copy(), G, mat, self.B.numpy(), self.Wm.numpy(), self.pb.h, self.rJ); n = self.n
        dof = 3 * np.arange(n)[:, None] + np.arange(3); row = np.repeat(dof[:, :, None], 3, 2); col = np.repeat(dof[:, None, :], 3, 1)
        K = vr.K_el(E, G, psd=True) + sps.csr_matrix((self.Kn.numpy().ravel(), (row.ravel(), col.ravel())), shape=(3 * n, 3 * n)) + sps.diags(np.repeat(G["m"] * (1.0 / c.h ** 2 + c.damp / c.h), 3))
        self.lu = spl.splu(((K + K.T) * 0.5).tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True), diag_pivot_thresh=0.0); self.nfac = getattr(self, "nfac", 0) + 1

    def lin_solve(self, c, rhs, tr=0, tol=1e-2, maxit=60, nps=0):
        """K y = rhs (exact tangent at self.x, tr = 1: transpose), GMRES preconditioned by the stored LU. Returns y, matvecs, converged."""
        import scipy.sparse.linalg as spl
        n3 = 3 * self.n; cnt = [0]

        def mv(v):
            cnt[0] += 1; return self.Kv(c, v, tr, nps).ravel()
        A = spl.LinearOperator((n3, n3), matvec=mv, dtype=np.float64); M = spl.LinearOperator((n3, n3), matvec=self.lu.solve, dtype=np.float64)
        y, info = spl.gmres(A, rhs.ravel(), M=M, rtol=tol, atol=0.0, restart=40, maxiter=5)
        return y.reshape(-1, 3), cnt[0], info == 0

    def solve_step(self, k, x1, x2, B, Wm, tol=1e-6, max_sweeps=5, max_newton=60, **kw):
        """One implicit step. VBD sweeps first (max_sweeps), then Newton: direction from the exact tangent (GMRES, lagged-LU preconditioner; the LU direction
        itself when GMRES fails or gives no descent), backtracking on the incremental potential."""
        c = self.con(k); x0 = 2 * x1 - x2 if k > 1 else x1; self.load(x0, x1, x2, B, Wm)
        for _ in range(max_sweeps):
            self.sweep(c)
        r, ref = self.residual(c); nn = 0; nmv = 0; stall = 0; nfac0 = getattr(self, "nfac", 0)
        if not hasattr(self, "lu"):
            self.factor(c)
        sec = 1
        while r > tol * ref and nn < max_newton:
            R = self.R.numpy().copy(); xn = self.x.numpy().copy(); e0 = self.energy(c); done = False
            for attempt in range(3):
                if attempt == 0:
                    dx, mvs, ok = self.lin_solve(c, -R, nps=sec); nmv += mvs                       # sec = 1: secant friction stiffness; 0: exact tangent
                    if not ok or mvs > getattr(self, "mvref", 25):
                        self.factor(c); dx, mvs, ok = self.lin_solve(c, -R, nps=sec); nmv += mvs
                elif attempt == 1:
                    self.factor(c); dx = -self.lu.solve(R.ravel()).reshape(-1, 3)
                else:
                    Hi = self.blocks(c); dx = -np.einsum("nij,nj->ni", Hi, R)
                slope = float((R * dx).sum())
                if slope >= 0.0:
                    continue
                a = min(1.0, 5.0e-3 / max(float(np.abs(dx).max()), 1e-30))                            # node displacement cap 5 mm per iteration
                while a > 1e-7:
                    self.setx(xn + a * dx); e1 = self.energy(c)
                    if e1 <= e0 + 1e-4 * a * slope + 1e-14 * abs(e0):
                        done = True; break
                    a *= 0.5
                if done:
                    break
            if not done:                                                                               # no acceptable Newton step: VBD sweeps, then try again
                self.setx(xn); stall += 1
                if stall > 3:
                    self.residual(c); break
                for _ in range(10):
                    self.sweep(c)
            r, ref = self.residual(c); nn += 1
            sec = 0 if (done and a == 1.0 and r < 1e-2 * ref) else (1 if (not done or a < 0.5) else sec)    # exact tangent once full steps are accepted near the solution
        self.stats["sweeps"].append(max_sweeps); self.stats["newton"].append(nn); self.stats["res"].append(r / ref)
        self.stats.setdefault("mv", []).append(nmv); self.stats.setdefault("fac", []).append(getattr(self, "nfac", 0) - nfac0)
        return self.x.numpy().copy(), -self.fs.numpy().copy().sum(0), c

    def forward(self, th, tol=1e-6, max_sweeps=400, keep=True, log=None):
        X0 = self.set_theta(th); pb = self.pb; xs = [X0, X0]; B = np.zeros((self.ne, 3, 3)); Wm = np.zeros(self.ne); Bs = [B]; Wms = [Wm]; Fs = np.zeros((pb.N + 1, 3))
        self.stats = dict(sweeps=[], newton=[], res=[], mv=[], fac=[]); G, mat = self.bld[0], self.bld[1]; t0 = time.time(); jmin = 1e9
        for k in range(1, pb.N + 1):
            x, Fs[k], _ = self.solve_step(k, xs[-1], xs[-2], B, Wm, tol, max_sweeps)
            E = vr.elem(x, G, mat, B, Wm, pb.h, np.ones(self.ne)); B, Wm, _ = vr.hist_update(E); jmin = min(jmin, float(E["J"].min()))
            xs.append(x)
            if keep:
                Bs.append(B); Wms.append(Wm)
            if log and k % log == 0:
                print(f"step {k}/{pb.N} newton {self.stats['newton'][-1]} mv {self.stats['mv'][-1]} fac {self.stats['fac'][-1]} res {self.stats['res'][-1]:.2e} t {time.time() - t0:.0f}s", flush=True)
        return dict(xs=xs, Bs=Bs, Wms=Wms, Fs=Fs, th=dict(th), jmin=jmin, wall=time.time() - t0, stats={a: np.array(b) for a, b in self.stats.items()})
