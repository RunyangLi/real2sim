"""Stage 3 variant module. Production code, s1_var.py and s2_var.py are untouched; s2_var helpers are imported.
New against s2_var.run_poke_v2 (cmode 1 = per-area contact only):
  hyperfoam evaluation with one pow per principal stretch (dW/dl, d2W/dl2 and W from the same power; W only on recorded substeps)
      mat 1: SVD and stretch functions in float64 (stage 2 law, same numbers up to rounding)
      mat 2: SVD and stretch functions in float32 (stress, Prony, positions and everything else in float64)
      mat 3: SVD in float64, stretch functions in float32
  instances: n independent copies of the dice in one simulation (shifted by off[k]; the stick of instance k is shifted by off[k] too);
      per-tet hyperfoam mu0, alpha and Prony amplitudes, so that every instance can carry its own material; forces and records per instance.
  hlmin: lower stretch bound (below it dW/dl continues linearly), a 3A option.
  selective mass scaling (dt_target > 0): fixed step dt_target; every n_ms substeps each tet whose stable step
      0.4 alt_e / sqrt(margin k_e / rho) is below dt_target gets density rho_e' = margin k_e (dt_target / (0.4 alt_e))^2, the excess
      (rho_e' - rho) vol_e / 4 going to each of its nodes. Gravity acts on the original mass, the contact stiffness stays k_A A_i.
  time scaling ts (pokes only): stick speed x ts (frame interval 1 / (fps ts)), every Prony tau / ts, settle time / ts, settle damping x ts.
  per-frame energies (last substep): elastic energy sum vol psi and kinetic energy sum 1/2 m v^2 (current masses), added mass.
  anchors: the s1_var.HK_anchor rule applied to every instance; the anchored node positions can be kept (start states of poke segments).
"""
import time
import numpy as np
import warp as wp
import drop_sim as DS
import s1_var as SV
import s2_var as S2V

wp.config.quiet = True
NREC_PF = 25
NRECF = 7


@wp.func
def hf3_d(l: wp.float64, mu: wp.float64, a: wp.float64, lmin: wp.float64, ww: int):
    """(dW/dl, d2W/dl2 at max(l, lmin), W) of one principal stretch; below lmin dW/dl continues linearly (s2_var.hf_dw / hf_w / hf_d2)."""
    c = wp.float64(2.0) * mu / a
    ll = wp.max(l, lmin)
    p = wp.pow(ll, a - wp.float64(2.0))
    il = wp.float64(1.0) / ll
    d0 = c * (p * ll - il)
    d2 = c * ((a - wp.float64(1.0)) * p + il * il)
    t = l - ll
    w = wp.float64(0.0)
    if ww == 1:
        w = c / a * (p * ll * ll - wp.float64(1.0)) - c * wp.log(ll) + d0 * t + wp.float64(0.5) * d2 * t * t
    return wp.vec3d(d0 + d2 * t, d2, w)


@wp.func
def hf3_f(l: wp.float32, mu: wp.float32, a: wp.float32, lmin: wp.float32, ww: int):
    c = wp.float32(2.0) * mu / a
    ll = wp.max(l, lmin)
    p = wp.pow(ll, a - wp.float32(2.0))
    il = wp.float32(1.0) / ll
    d0 = c * (p * ll - il)
    d2 = c * ((a - wp.float32(1.0)) * p + il * il)
    t = l - ll
    w = wp.float32(0.0)
    if ww == 1:
        w = c / a * (p * ll * ll - wp.float32(1.0)) - c * wp.log(ll) + d0 * t + wp.float32(0.5) * d2 * t * t
    return wp.vec3d(wp.float64(d0 + d2 * t), wp.float64(d2), wp.float64(w))


@wp.func
def hf3(l: wp.float64, mu: wp.float64, a: wp.float64, lmin: wp.float64, ww: int, prec: int):
    if prec == 1:
        return hf3_f(wp.float32(l), wp.float32(mu), wp.float32(a), wp.float32(lmin), ww)
    return hf3_d(l, mu, a, lmin, ww)


@wp.kernel
def k_tets_v3(x: wp.array(dtype=wp.vec3d), tets: wp.array2d(dtype=wp.int32), Dmi: wp.array(dtype=wp.mat33d), vol: wp.array(dtype=wp.float64),
              mu: wp.float64, lnh: wp.float64, alpha: wp.float64, nterm: int, gt: wp.array2d(dtype=wp.float64), dec: wp.array(dtype=wp.float64),
              cf: wp.array(dtype=wp.float64), Sprev: wp.array(dtype=wp.mat33d), hist: wp.array2d(dtype=wp.mat33d), f: wp.array(dtype=wp.vec3d),
              jrun: wp.array(dtype=wp.float64), jstep: wp.array(dtype=wp.int32), jfr: wp.array(dtype=wp.float64), st: int,
              mat: int, hmu: wp.array(dtype=wp.float64), ha: wp.array(dtype=wp.float64), hlmin: wp.float64, kmax: wp.array(dtype=wp.float64),
              kte: wp.array(dtype=wp.float64), tinst: wp.array(dtype=wp.int32), erec: wp.array3d(dtype=wp.float64), kf: int, rec_e: int):
    e = wp.tid()
    i = tets[e, 0]; j = tets[e, 1]; k = tets[e, 2]; l = tets[e, 3]
    x0 = x[i]
    F = wp.matrix_from_cols(x[j] - x0, x[k] - x0, x[l] - x0) * Dmi[e]
    f0 = wp.vec3d(F[0, 0], F[1, 0], F[2, 0]); f1 = wp.vec3d(F[0, 1], F[1, 1], F[2, 1]); f2 = wp.vec3d(F[0, 2], F[1, 2], F[2, 2])
    C = wp.matrix_from_cols(wp.cross(f1, f2), wp.cross(f2, f0), wp.cross(f0, f1))
    J = wp.dot(f0, wp.cross(f1, f2))
    if J < jrun[e]:
        jrun[e] = J
        jstep[e] = st
    if J < jfr[e]:
        jfr[e] = J
    Pe = mu * F + (lnh * (J - alpha)) * C
    psi = wp.float64(0.5) * mu * (wp.dot(f0, f0) + wp.dot(f1, f1) + wp.dot(f2, f2) - wp.float64(3.0)) + wp.float64(0.5) * lnh * (J - alpha) * (J - alpha) \
        - wp.float64(0.5) * lnh * (wp.float64(1.0) - alpha) * (wp.float64(1.0) - alpha)
    if mat >= 1:
        U = wp.mat33d()
        s = wp.vec3d()
        V = wp.mat33d()
        if mat == 2:                                                                                   # SVD in float32
            Ff = wp.mat33f(wp.float32(F[0, 0]), wp.float32(F[0, 1]), wp.float32(F[0, 2]), wp.float32(F[1, 0]), wp.float32(F[1, 1]), wp.float32(F[1, 2]),
                           wp.float32(F[2, 0]), wp.float32(F[2, 1]), wp.float32(F[2, 2]))
            Uf = wp.mat33f()
            sf = wp.vec3f()
            Vf = wp.mat33f()
            wp.svd3(Ff, Uf, sf, Vf)
            U = wp.mat33d(wp.float64(Uf[0, 0]), wp.float64(Uf[0, 1]), wp.float64(Uf[0, 2]), wp.float64(Uf[1, 0]), wp.float64(Uf[1, 1]), wp.float64(Uf[1, 2]),
                          wp.float64(Uf[2, 0]), wp.float64(Uf[2, 1]), wp.float64(Uf[2, 2]))
            V = wp.mat33d(wp.float64(Vf[0, 0]), wp.float64(Vf[0, 1]), wp.float64(Vf[0, 2]), wp.float64(Vf[1, 0]), wp.float64(Vf[1, 1]), wp.float64(Vf[1, 2]),
                          wp.float64(Vf[2, 0]), wp.float64(Vf[2, 1]), wp.float64(Vf[2, 2]))
            s = wp.vec3d(wp.float64(sf[0]), wp.float64(sf[1]), wp.float64(sf[2]))
        else:
            wp.svd3(F, U, s, V)
        prec = 0
        if mat >= 2:
            prec = 1
        m_ = hmu[e]
        a_ = ha[e]
        r0 = hf3(s[0], m_, a_, hlmin, rec_e, prec)
        r1 = hf3(s[1], m_, a_, hlmin, rec_e, prec)
        r2 = hf3(s[2], m_, a_, hlmin, rec_e, prec)
        Pe = U * wp.diag(wp.vec3d(r0[0], r1[0], r2[0])) * wp.transpose(V)
        psi = r0[2] + r1[2] + r2[2]
        kt = wp.max(r0[1], wp.max(r1[1], r2[1]))
        kte[e] = kt
        wp.atomic_max(kmax, 0, kt)
    P = Pe
    if nterm > 0:
        Jc = wp.max(J, wp.float64(0.1))
        Se = (wp.transpose(C) * Pe) * (wp.float64(1.0) / Jc)
        dS = Se - Sprev[e]
        over = wp.mat33d()
        for q in range(nterm):
            hq = dec[q] * hist[e, q] + cf[q] * dS
            hist[e, q] = hq
            over = over + gt[e, q] * (hq - Se)
        Sprev[e] = Se
        P = Pe + F * over
    H = (P * wp.transpose(Dmi[e])) * (-vol[e])
    h1 = wp.vec3d(H[0, 0], H[1, 0], H[2, 0]); h2 = wp.vec3d(H[0, 1], H[1, 1], H[2, 1]); h3 = wp.vec3d(H[0, 2], H[1, 2], H[2, 2])
    wp.atomic_add(f, j, h1); wp.atomic_add(f, k, h2); wp.atomic_add(f, l, h3); wp.atomic_add(f, i, -(h1 + h2 + h3))
    if rec_e == 1:
        wp.atomic_add(erec, tinst[e], kf, 0, vol[e] * psi)


@wp.kernel
def k_mass_add(kte: wp.array(dtype=wp.float64), tets: wp.array2d(dtype=wp.int32), vol: wp.array(dtype=wp.float64), alt: wp.array(dtype=wp.float64),
               rho: wp.float64, dtt: wp.float64, margin: wp.float64, madd: wp.array(dtype=wp.float64)):
    """Selective mass scaling: density the tet needs to meet the target step; the excess goes to its four nodes."""
    e = wp.tid()
    q = dtt / (wp.float64(0.4) * alt[e])
    r = margin * kte[e] * q * q
    if r > rho:
        dm = wp.float64(0.25) * (r - rho) * vol[e]
        wp.atomic_add(madd, tets[e, 0], dm); wp.atomic_add(madd, tets[e, 1], dm); wp.atomic_add(madd, tets[e, 2], dm); wp.atomic_add(madd, tets[e, 3], dm)


@wp.kernel
def k_mass_set(m: wp.array(dtype=wp.float64), m0: wp.array(dtype=wp.float64), madd: wp.array(dtype=wp.float64), ninst: wp.array(dtype=wp.int32),
               mtot: wp.array(dtype=wp.float64)):
    i = wp.tid()
    m[i] = m0[i] + madd[i]
    wp.atomic_add(mtot, ninst[i], madd[i])


@wp.kernel
def k_nodes_pv3(x: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3d), f: wp.array(dtype=wp.vec3d), m: wp.array(dtype=wp.float64),
                m0: wp.array(dtype=wp.float64), dt: wp.float64, g: wp.vec3d, damp: wp.float64, zf: wp.float64, mu_f: wp.float64,
                tip: wp.vec3d, ax: wp.vec3d, rad: wp.float64, length: wp.float64, vs: wp.vec3d, mu_s: wp.float64, mu_sd: wp.float64,
                fs: wp.array(dtype=wp.vec3d), rf: wp.float64, rec: wp.array3d(dtype=wp.float64), st: int, recf: wp.array3d(dtype=wp.float64), kf: int,
                area: wp.array(dtype=wp.float64), kA: wp.float64, zeta: wp.float64, ninst: wp.array(dtype=wp.int32), off: wp.array(dtype=wp.vec3d),
                erec: wp.array3d(dtype=wp.float64), rec_e: int):
    """s2_var.k_nodes_pv2 with cmode 1 (per-area contact), the current node masses (mass scaling; gravity on the original mass),
    and instances (own stick offset, force accumulator and records). recf columns as s2_var plus 6: floor normal force (summed)."""
    i = wp.tid()
    ins = ninst[i]
    vi = v[i]
    mi = m[i]
    a = f[i] / mi + g * (m0[i] / mi) - damp * vi
    vn = vi + dt * a
    xi = x[i]
    k2 = kA * area[i] / mi
    pen = zf - xi[2]
    if pen > wp.float64(0.0):
        an = k2 * pen
        if zeta > wp.float64(0.0):
            an = wp.max(an - wp.float64(2.0) * zeta * wp.sqrt(k2) * vn[2], wp.float64(0.0))
        vn = vn + wp.vec3d(wp.float64(0.0), wp.float64(0.0), dt * an)
        vt = wp.vec3d(vn[0], vn[1], wp.float64(0.0))
        s = wp.length(vt)
        ff = wp.float64(0.0)
        if s > wp.float64(0.0):
            vn = vn - vt * (wp.min(mu_f * an * dt, s) / s)
            ff = mi * wp.min(mu_f * an * dt, s) / dt
        wp.atomic_add(recf, ins, kf, 6, mi * an)
        wp.atomic_max(recf, ins, kf, 1, pen); wp.atomic_add(recf, ins, kf, 4, wp.float64(1.0))
        if st >= 0:
            wp.atomic_add(rec, ins, st, 17, mi * an); wp.atomic_add(rec, ins, st, 18, xi[0] * mi * an); wp.atomic_add(rec, ins, st, 19, xi[1] * mi * an)
            wp.atomic_add(rec, ins, st, 20, wp.float64(1.0)); wp.atomic_max(rec, ins, st, 21, pen); wp.atomic_add(rec, ins, st, 22, ff)
    q = xi - (tip + off[ins])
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
                if zeta > wp.float64(0.0):
                    an = wp.max(an - wp.float64(2.0) * zeta * wp.sqrt(k2) * wp.dot(vn - vs, n), wp.float64(0.0))
                dv = n * (dt * an)
                vrel = vn + dv - vs
                vt = vrel - wp.dot(vrel, n) * n
                s = wp.length(vt)
                if s > wp.float64(0.0):
                    dv = dv - vt * (wp.min(mu_c * an * dt, s) / s)
                vn = vn + dv
                wp.atomic_add(fs, ins, (-mi / dt) * dv)
                fn_ = (-mi * an) * n
                ft_ = (-mi / dt) * dv - fn_
                wp.atomic_max(recf, ins, kf, 0, pe); wp.atomic_add(recf, ins, kf, 2, wp.float64(1.0))
                wp.atomic_add(recf, ins, kf, 3, wp.float64(cls)); wp.atomic_add(recf, ins, kf, 5, wp.float64(tor))
                if st >= 0:
                    o = cls * 6
                    wp.atomic_add(rec, ins, st, o + 0, fn_[0]); wp.atomic_add(rec, ins, st, o + 1, fn_[1]); wp.atomic_add(rec, ins, st, o + 2, fn_[2])
                    wp.atomic_add(rec, ins, st, o + 3, ft_[0]); wp.atomic_add(rec, ins, st, o + 4, ft_[1]); wp.atomic_add(rec, ins, st, o + 5, ft_[2])
                    wp.atomic_add(rec, ins, st, 12 + cls, wp.float64(1.0)); wp.atomic_add(rec, ins, st, 14, wp.float64(tor))
                    wp.atomic_max(rec, ins, st, 15 + cls, pe)
                    wp.atomic_add(rec, ins, st, 23 + cls, mi * an)
    v[i] = vn
    x[i] = xi + dt * vn
    f[i] = wp.vec3d()
    if rec_e == 1:
        wp.atomic_add(erec, ins, kf, 1, wp.float64(0.5) * mi * wp.dot(vn, vn))


# ------------------------------------------------------------------------------------------------------------------------------ helpers
def tet_altitudes(V, T):
    X = V[T]; vol = np.abs(np.linalg.det(np.transpose(X[:, 1:] - X[:, :1], (0, 2, 1)))) / 6.0
    fa = [0.5 * np.linalg.norm(np.cross(X[:, b] - X[:, a], X[:, c] - X[:, a]), axis=1) for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))]
    return 3.0 * vol / np.max(fa, axis=0)


def make_batch(V, T, tri, n, spacing=0.40):
    """n copies of the mesh side by side along y (offset k * spacing): stacked V, T, tri, node / tet instance ids, offsets."""
    nv = len(V); off = np.array([[0.0, k * spacing, 0.0] for k in range(n)])
    Vb = np.concatenate([V + off[k] for k in range(n)]); Tb = np.concatenate([T + k * nv for k in range(n)]); trib = np.concatenate([tri + k * nv for k in range(n)])
    return Vb, Tb, trib, np.repeat(np.arange(n), nv).astype(np.int32), np.repeat(np.arange(n), len(T)).astype(np.int32), off


def anchor_rz(X, m, Vref, Rt, pt):
    """s1_var.HK_anchor on a node array: yaw about the vertical through the centre of mass and horizontal shift to the fitted pose (Rt, pt).
    Returns the new positions, the rotation Rz (for the velocities) and yaw (deg), shift (m)."""
    c = (m[:, None] * X).sum(0) / m.sum(); A = ((X - c) * m[:, None]).T @ (Vref - (m[:, None] * Vref).sum(0) / m.sum())
    U, _, Vt = np.linalg.svd(A); Rs = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt; dR = np.asarray(Rt) @ Rs.T
    a = np.arctan2(dR[1, 0], dR[0, 0]); Rz = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    Xn = (X - c) @ Rz.T + c; Xn[:, :2] += np.asarray(pt)[:2] - c[:2]
    return Xn, Rz, float(np.degrees(a)), (np.asarray(pt)[:2] - c[:2]).tolist()


def run_poke_v3(self, X0, tips, axes, V1=None, n_inst=1, tinst=None, ninst=None, off=None, mat=1, hmu=28909.2, ha=8.0, gterms=((0.3, 0.3),),
                taus=(0.003, 0.3), hlmin=0.05, E=None, nu=0.0, rad=0.010, length=0.19, mu_s=0.5, mu_side=0.0, mu_f=0.3, fps=30.0, kA=1.2e8, zeta=0.0,
                z_floor=0.0, gravity=9.81, settle=0.2, settle_damp=30.0, anchors=None, keep_anchor=False, rf=0.0, win=None, n_run=None, dt_target=0.0,
                margin=1.5, n_ms=10, ts=1.0, sub_cap=24, dt_fixed=None, sync_every=0):
    """Poke run of n_inst instances. hmu, ha: per instance (scalar or length n_inst); gterms: Prony amplitudes per instance, (n_inst, nterm);
    taus: time constants (shared). mat 0: stable neo-Hookean of (E, nu) (all instances); 1-3: hyperfoam (see the module notes).
    Step: dt_target > 0: fixed, with selective mass scaling; dt_fixed: fixed, no mass scaling; else the stage 2 rule (per frame, global).
    X0: stacked start positions; V1: reference positions of one instance (anchors and rigid poses; default self.V)."""
    d = self.device; ne = len(self.T); nn = len(self.V)
    tinst = np.zeros(ne, np.int32) if tinst is None else np.asarray(tinst, np.int32); ninst = np.zeros(nn, np.int32) if ninst is None else np.asarray(ninst, np.int32)
    off = np.zeros((n_inst, 3)) if off is None else np.asarray(off, float); V1 = self.V if V1 is None else np.asarray(V1, float)
    hmu_i = np.broadcast_to(np.asarray(hmu, float), (n_inst,)).copy(); ha_i = np.broadcast_to(np.asarray(ha, float), (n_inst,)).copy()
    E = 2.0 * float(hmu_i.max()) if E is None else E
    if mat == 0:
        mu, lam = DS.lame(E, nu); lnh = lam + mu; alpha = 1.0 + mu / lnh
    else:
        mu, lnh, alpha = 0.0, 0.0, 1.0
    fps_s = fps * ts; taus = [t / ts for t in taus]; settle_s = settle / ts; sdamp = settle_damp * ts
    dts = 0.4 * self.dt_stable(E, nu) if mat == 0 else 0.4 * self.alt / np.sqrt(2.0 * float(hmu_i.max()) / self.rho)
    dtc = S2V.contact_dt(self, kA)[0]
    if dt_target > 0:
        assert dt_target <= dtc, "target step above the contact limit"
        dt = dt_target
    else:
        dt = dt_fixed if dt_fixed else min(dts, dtc)
    sub = int(np.ceil(1.0 / fps_s / dt)); dt = 1.0 / fps_s / sub; sub0 = sub
    g = np.asarray(gterms, float).reshape(n_inst if np.asarray(gterms).ndim == 2 else 1, -1); g = np.broadcast_to(g, (n_inst, g.shape[1])); nt = g.shape[1]
    gt_w = wp.array(g[tinst] if nt else np.zeros((ne, 1)), dtype=wp.float64, device=d)
    assert len(taus) >= nt

    def prony(dt_):
        dec = wp.array([np.exp(-dt_ / t) for t in taus[:nt]] or [0.0], dtype=wp.float64, device=d)
        cf = wp.array([(1.0 - np.exp(-dt_ / t)) / (dt_ / t) for t in taus[:nt]] or [0.0], dtype=wp.float64, device=d)
        return dec, cf
    dec, cf = prony(dt)
    hm = wp.array(hmu_i[tinst], dtype=wp.float64, device=d); hav = wp.array(ha_i[tinst], dtype=wp.float64, device=d)
    Sprev = wp.zeros(ne, dtype=wp.mat33d, device=d); hist = wp.zeros((ne, max(nt, 1)), dtype=wp.mat33d, device=d)
    m0n = self.masses(); m0 = wp.array(m0n, dtype=wp.float64, device=d); m = wp.array(m0n, dtype=wp.float64, device=d)
    madd = wp.zeros(nn, dtype=wp.float64, device=d); mtot = wp.zeros(n_inst, dtype=wp.float64, device=d)
    area = wp.array(S2V.node_area_all(self), dtype=wp.float64, device=d)
    alt = wp.array(tet_altitudes(self.V, self.T), dtype=wp.float64, device=d)
    x = wp.array(np.asarray(X0, float), dtype=wp.vec3d, device=d); v = wp.zeros(nn, dtype=wp.vec3d, device=d); f = wp.zeros(nn, dtype=wp.vec3d, device=d)
    fs = wp.zeros(n_inst, dtype=wp.vec3d, device=d)
    tw = wp.array(tinst, dtype=wp.int32, device=d); nw_ = wp.array(ninst, dtype=wp.int32, device=d); offw = wp.array(off, dtype=wp.vec3d, device=d)
    gv = wp.vec3d(0.0, 0.0, -gravity)
    tips = np.asarray(tips, float); axes = np.asarray(axes, float); nf = len(tips) if n_run is None else min(len(tips), n_run)
    w0, w1 = win if win is not None else (nf, nf - 1); nw = max(w1 - w0 + 1, 0)
    rec = wp.zeros((n_inst, max(nw, 1), NREC_PF), dtype=wp.float64, device=d); recf = wp.zeros((n_inst, nf, NRECF), dtype=wp.float64, device=d)
    erec = wp.zeros((n_inst, nf, 2), dtype=wp.float64, device=d)
    jrun = wp.array(np.full(ne, 1.0e9), dtype=wp.float64, device=d); jstep = wp.zeros(ne, dtype=wp.int32, device=d)
    jfr = wp.array(np.full(ne, 1.0e9), dtype=wp.float64, device=d); kmax = wp.zeros(1, dtype=wp.float64, device=d); kte = wp.zeros(ne, dtype=wp.float64, device=d)
    ctr = dict(st=-1, kf=0, gst=0, dt=dt, n=0)
    mu_ = wp.float64(mu); lnh_ = wp.float64(lnh); al_ = wp.float64(alpha); hl_ = wp.float64(hlmin); kA_ = wp.float64(kA); ze_ = wp.float64(zeta)
    rad_ = wp.float64(rad); len_ = wp.float64(length); mus_ = wp.float64(mu_s); musd_ = wp.float64(mu_side); muf_ = wp.float64(mu_f); rf_ = wp.float64(rf)
    zf_ = wp.float64(z_floor); rho_ = wp.float64(self.rho); mg_ = wp.float64(margin)
    nidx = [np.where(ninst == k)[0] for k in range(n_inst)]; m_inst = np.array([m0n[ix].sum() for ix in nidx])

    def step(tp, ux, vel, dmp, last):
        dt_ = wp.float64(ctr["dt"]); re = 1 if last else 0
        wp.launch(k_tets_v3, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, mu_, lnh_, al_, nt, gt_w, dec, cf, Sprev, hist, f, jrun, jstep, jfr, ctr["gst"],
                                             mat, hm, hav, hl_, kmax, kte, tw, erec, ctr["kf"], re], device=d)
        if dt_target > 0 and mat >= 1 and ctr["n"] % n_ms == 0:
            madd.zero_(); mtot.zero_()
            wp.launch(k_mass_add, dim=ne, inputs=[kte, self.tets, self.wvol, alt, rho_, dt_, mg_, madd], device=d)
            wp.launch(k_mass_set, dim=nn, inputs=[m, m0, madd, nw_, mtot], device=d)
        wp.launch(k_nodes_pv3, dim=nn, inputs=[x, v, f, m, m0, dt_, gv, wp.float64(dmp), zf_, muf_, wp.vec3d(*tp), wp.vec3d(*ux), rad_, len_,
                                               wp.vec3d(*vel), mus_, musd_, fs, rf_, rec, ctr["st"], recf, ctr["kf"], area, kA_, ze_, nw_, offw, erec, re], device=d)
        ctr["gst"] += 1; ctr["n"] += 1

    t_start = time.time(); zero = (0.0, 0.0, 0.0)
    for _ in range(int(round(settle_s / dt))):
        step(tips[0], axes[0], zero, sdamp, False)
    ctr["gst"] = 0
    F = np.zeros((n_inst, nf, 3)); DTf = np.zeros(nf); KT = np.zeros(nf); MADD = np.zeros((n_inst, nf)); SUBf = np.zeros(nf)
    Xw = np.zeros((nw, nn, 3), np.float32); JF = np.zeros((nw, ne), np.float32); SUBw = np.zeros(nw); anc = {}; Xanc = {}
    Cf = np.zeros((n_inst, nf, 3)); Rf = np.zeros((n_inst, nf, 3, 3))
    X = x.numpy()
    for kk in range(n_inst):
        Rf[kk, 0], Cf[kk, 0] = SV.rigid(X[nidx[kk]] - off[kk], m0n[nidx[kk]], V1)
    kt_prev = float(kmax.numpy()[0]); CAP = [sub0]; nsub = 0
    FAIL = np.full(n_inst, -1)
    for k in range(1, nf):
        if mat >= 1 and dt_target <= 0 and not dt_fixed:
            dte = S2V.hf_dt(self, max(kt_prev, 2.0 * float(hmu_i.max())))
            dtn = min(dts, dte, dtc); subn = int(np.ceil(1.0 / fps_s / dtn)); CAP[0] = max(CAP[0], subn); subn = min(subn, sub_cap * sub0)
            if subn != sub:
                sub = subn; ctr["dt"] = 1.0 / fps_s / sub; dec, cf = prony(ctr["dt"])
        kmax.zero_(); fs.zero_(); vel = (tips[k] - tips[k - 1]) * fps_s; ctr["kf"] = k
        inw = w0 <= k <= w1
        if k == w0:
            jrun.assign(np.full(ne, 1.0e9)); ctr["gst"] = 0
        if inw:
            jfr.assign(np.full(ne, 1.0e9))
        ctr["st"] = (k - w0) if inw else -1
        for s_ in range(sub):
            w = (s_ + 1) / sub; tp = (1 - w) * tips[k - 1] + w * tips[k]; ux = (1 - w) * axes[k - 1] + w * axes[k]; ux = ux / np.linalg.norm(ux)
            step(tp, ux, vel, 0.0, s_ == sub - 1)
        nsub += sub
        kt_prev = float(kmax.numpy()[0]); KT[k] = kt_prev
        X = x.numpy()
        for kk in range(n_inst):                                                                   # an instance that blew up is marked and left alone
            if FAIL[kk] < 0 and (not np.isfinite(X[nidx[kk]]).all() or np.abs(X[nidx[kk]] - off[kk]).max() > 2.0):
                FAIL[kk] = k
        if (FAIL >= 0).all():
            raise FloatingPointError(f"every instance failed (frames {FAIL.tolist()})")
        if anchors and k in anchors:
            Vv = v.numpy(); vb = Vv.copy(); ent = []
            for kk in range(n_inst):
                ix = nidx[kk]
                if FAIL[kk] >= 0:
                    ent.append(dict(failed=True)); continue
                Xn, Rz, yaw, sh = anchor_rz(X[ix] - off[kk], m0n[ix], V1, *anchors[k]); X[ix] = Xn + off[kk]; Vv[ix] = Vv[ix] @ Rz.T
                ent.append(dict(yaw_deg=yaw, shift_m=sh, dKE_J=float(0.5 * (m0n[ix] * ((Vv[ix] ** 2).sum(1) - (vb[ix] ** 2).sum(1))).sum())))
            x.assign(wp.array(X, dtype=wp.vec3d, device=d)); v.assign(wp.array(Vv, dtype=wp.vec3d, device=d)); anc[k] = ent
            if keep_anchor:
                Xanc[k] = X.copy()
            X = x.numpy()
        F[:, k] = fs.numpy() / sub; DTf[k] = ctr["dt"]; SUBf[k] = sub; MADD[:, k] = mtot.numpy()
        for kk in range(n_inst):
            if FAIL[kk] >= 0:
                Rf[kk, k] = np.nan; Cf[kk, k] = np.nan
            else:
                Rf[kk, k], Cf[kk, k] = SV.rigid(X[nidx[kk]] - off[kk], m0n[nidx[kk]], V1)
        if inw:
            Xw[k - w0] = X; JF[k - w0] = jfr.numpy(); SUBw[k - w0] = sub
    wall = time.time() - t_start
    R = rec.numpy(); RF = recf.numpy()
    if nw:
        sums = [c for c in range(NREC_PF) if c not in (15, 16, 21)]
        R[:, :, sums] /= SUBw[None, :, None]
    RF[:, :, 6] /= np.maximum(SUBf, 1)[None, :]
    return dict(F=F, dt=dt, sub=sub0, rec=R, recf=RF, erec=erec.numpy(), madd_frac=MADD / m_inst[:, None], R=Rf, c=Cf, Xw=Xw, JF=JF, jrun=jrun.numpy(),
                jstep=jstep.numpy(), win=(w0, w1), nf=nf, dt_frames=DTf, kt_frames=KT, sub_w=SUBw, sub_f=SUBf, sub_needed_max=CAP[0], sub_cap=sub_cap * sub0,
                anchors=anc, Xanc=Xanc, failed=FAIL, ts=ts, fps_sim=fps_s, nsub=nsub, wall=wall, Xend=x.numpy(), nidx=nidx, off=off, m_inst=m_inst)
