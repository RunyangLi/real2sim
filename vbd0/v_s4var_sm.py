"""Stage 5 variant module: stage4/s4_var.py with the changes listed in stage5/gen_s5var.py (diff: stage5_kernels.diff).
Stage 4 variant module (production code and stages 1-3 untouched; s2_var / s3_var helpers imported).
k_tets_v4 = s3_var.k_tets_v3 with a material law per tet and an optional rate-independent hysteresis:
  law 0: hyperfoam beta = 0 (s3_var.hf3: hmu = mu0, ha = alpha), the stage 3 law, same numbers.
  law 1: separable foam, W = sum w(l_i), principal nominal stress P_i = w'(l_i), Poisson ratio 0 (hmu = sigma_p, ha = eps_p):
         l < 1 (e = 1 - l): w' = -sigma_p [(1 - exp(-e / eps_p)) + eta e + d e^2 / (1 - e)];  l >= 1: w' = E_t / 2 (l - 1 / l)
         below hlmin w' continues linearly (as law 0). E0 = sigma_p (1 / eps_p + eta).
  hysteresis (hh < 1): W = undamaged elastic energy density, Wmax its running maximum; W >= Wmax: kappa = 1, Wmax = W;
         (stage 4 fix, B2: the tangent used for mass scaling, kte, adds the kappa(W) term: max_i kappa w''_i + dkappa/dW w'_i^2)
         else kappa = 1 - (1 - H) (1 - (W / Wmax)^s); W < 0.02 Wmax: Wmax = W. Elastic stress kappa P; Prony acts on the reduced stress.
run_poke_v4: s3_var.run_poke_v3 with k_tets_v4 (material per instance). run_drop_v4: s2_var.run_drop_v2 (hooked path) with k_tets_v4.
"""
import time
import numpy as np
import warp as wp
import drop_sim as DS
import s1_var as SV
import s2_var as S2V
import s3_var as S3V
from s3_var import k_mass_add, k_mass_set, k_nodes_pv3, tet_altitudes, make_batch, anchor_rz, hf3, NREC_PF, NRECF
from s2_var import k_nodes_dv2, prony_arrays, hf_dt, contact_dt, wc2_nodes, NREC_D

wp.config.quiet = True
MUB = [0.0]                                                                                             # stage 5: 5A.4 (a) background modulus (Pa)


@wp.func
def sf_d(l: wp.float64, sp: wp.float64, ep: wp.float64, eta: wp.float64, dd: wp.float64, et: wp.float64, lmin: wp.float64, ww: int):
    """Separable foam, one principal stretch: (w', w'', w) at l (w' linear below lmin)."""
    one = wp.float64(1.0)
    if l >= one:
        il = one / l
        w = wp.float64(0.0)
        if ww == 1:
            w = wp.float64(0.5) * et * (wp.float64(0.5) * (l * l - one) - wp.log(l))
        return wp.vec3d(wp.float64(0.5) * et * (l - il), wp.float64(0.5) * et * (one + il * il), w)
    ll = wp.max(l, lmin)
    e = one - ll
    ex = wp.exp(-e / ep)
    q = one / ll
    p0 = -sp * ((one - ex) + eta * e + dd * e * e * q)
    d2 = sp * (ex / ep + eta + dd * (wp.float64(2.0) * e - e * e) * q * q)
    t = l - ll
    w = wp.float64(0.0)
    if ww == 1:
        w = sp * (e - ep * (one - ex) + wp.float64(0.5) * eta * e * e + dd * (-e - wp.float64(0.5) * e * e - wp.log(ll))) + p0 * t + wp.float64(0.5) * d2 * t * t
    return wp.vec3d(p0 + d2 * t, d2, w)


@wp.func
def sf_f(l: wp.float32, sp: wp.float32, ep: wp.float32, eta: wp.float32, dd: wp.float32, et: wp.float32, lmin: wp.float32, ww: int):
    one = wp.float32(1.0)
    if l >= one:
        il = one / l
        w = wp.float32(0.0)
        if ww == 1:
            w = wp.float32(0.5) * et * (wp.float32(0.5) * (l * l - one) - wp.log(l))
        return wp.vec3d(wp.float64(wp.float32(0.5) * et * (l - il)), wp.float64(wp.float32(0.5) * et * (one + il * il)), wp.float64(w))
    ll = wp.max(l, lmin)
    e = one - ll
    ex = wp.exp(-e / ep)
    q = one / ll
    p0 = -sp * ((one - ex) + eta * e + dd * e * e * q)
    d2 = sp * (ex / ep + eta + dd * (wp.float32(2.0) * e - e * e) * q * q)
    t = l - ll
    w = wp.float32(0.0)
    if ww == 1:
        w = sp * (e - ep * (one - ex) + wp.float32(0.5) * eta * e * e + dd * (-e - wp.float32(0.5) * e * e - wp.log(ll))) + p0 * t + wp.float32(0.5) * d2 * t * t
    return wp.vec3d(wp.float64(p0 + d2 * t), wp.float64(d2), wp.float64(w))


@wp.func
def law_eval(l: wp.float64, law: int, sp: wp.float64, ep: wp.float64, eta: wp.float64, dd: wp.float64, et: wp.float64, lmin: wp.float64, ww: int, prec: int):
    if law == 0:
        return hf3(l, sp, ep, lmin, ww, prec)
    if prec == 1:
        return sf_f(wp.float32(l), wp.float32(sp), wp.float32(ep), wp.float32(eta), wp.float32(dd), wp.float32(et), wp.float32(lmin), ww)
    return sf_d(l, sp, ep, eta, dd, et, lmin, ww)


@wp.kernel
def k_tets_v4(x: wp.array(dtype=wp.vec3d), tets: wp.array2d(dtype=wp.int32), Dmi: wp.array(dtype=wp.mat33d), vol: wp.array(dtype=wp.float64),
              mu: wp.float64, lnh: wp.float64, alpha: wp.float64, nterm: int, gt: wp.array2d(dtype=wp.float64), dec: wp.array(dtype=wp.float64),
              cf: wp.array(dtype=wp.float64), Sprev: wp.array(dtype=wp.mat33d), hist: wp.array2d(dtype=wp.mat33d), f: wp.array(dtype=wp.vec3d),
              jrun: wp.array(dtype=wp.float64), jstep: wp.array(dtype=wp.int32), jfr: wp.array(dtype=wp.float64), st: int,
              mat: int, hmu: wp.array(dtype=wp.float64), ha: wp.array(dtype=wp.float64), hlmin: wp.float64, kmax: wp.array(dtype=wp.float64),
              kte: wp.array(dtype=wp.float64), tinst: wp.array(dtype=wp.int32), erec: wp.array3d(dtype=wp.float64), kf: int, rec_e: int,
              law: wp.array(dtype=wp.int32), eta: wp.array(dtype=wp.float64), dd: wp.array(dtype=wp.float64), et: wp.array(dtype=wp.float64),
              hh: wp.array(dtype=wp.float64), hs: wp.array(dtype=wp.float64), wmax: wp.array(dtype=wp.float64), kap: wp.array(dtype=wp.float64), mub: wp.float64):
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
        if mat == 2:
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
        lw = law[e]
        hy = 0
        if hh[e] < wp.float64(1.0):
            hy = 1
        ww = rec_e
        if hy == 1:
            ww = 1
        r0 = law_eval(s[0], lw, hmu[e], ha[e], eta[e], dd[e], et[e], hlmin, ww, prec)
        r1 = law_eval(s[1], lw, hmu[e], ha[e], eta[e], dd[e], et[e], hlmin, ww, prec)
        r2 = law_eval(s[2], lw, hmu[e], ha[e], eta[e], dd[e], et[e], hlmin, ww, prec)
        W = r0[2] + r1[2] + r2[2]
        kp = wp.float64(1.0)
        kt = wp.max(r0[1], wp.max(r1[1], r2[1]))
        if hy == 1:
            Wm = wmax[e]
            Wh = wp.max(W, wp.float64(0.0))                                                              # stage 5 (gen_s5var.py): W < 0 clamped, Wmax <= 0 = loading
            if Wh >= Wm or Wm <= wp.float64(0.0):
                wmax[e] = Wh
            else:
                rr = Wh / Wm
                kp = wp.float64(1.0) - (wp.float64(1.0) - hh[e]) * (wp.float64(1.0) - wp.pow(rr, hs[e]))
                gq = (wp.float64(1.0) - hh[e]) * hs[e] * wp.pow(rr, hs[e] - wp.float64(1.0)) / Wm     # d kappa / dW
                kt = wp.max(kp * r0[1] + gq * r0[0] * r0[0], wp.max(kp * r1[1] + gq * r1[0] * r1[0], kp * r2[1] + gq * r2[0] * r2[0]))
                if Wh < wp.float64(0.03) * Wm:
                    tsm = wp.clamp((Wh / Wm - wp.float64(0.01)) / wp.float64(0.02), wp.float64(0.0), wp.float64(1.0))
                    wmax[e] = Wh + (Wm - Wh) * tsm * tsm * (wp.float64(3.0) - wp.float64(2.0) * tsm)
        kap[e] = kp
        Pe = U * wp.diag(wp.vec3d(kp * r0[0], kp * r1[0], kp * r2[0])) * wp.transpose(V)
        psi = kp * W
        if mub > wp.float64(0.0):                                                                            # stage 5 (5A.4 a): weak isotropic background
            Jb = wp.max(J, wp.float64(0.05))
            Pe = Pe + mub * (F - C * (wp.float64(1.0) / Jb))
            psi = psi + wp.float64(0.5) * mub * (wp.dot(f0, f0) + wp.dot(f1, f1) + wp.dot(f2, f2) - wp.float64(3.0) - wp.float64(2.0) * wp.log(Jb))
            sm = wp.max(wp.min(s[0], wp.min(s[1], s[2])), wp.float64(0.05))
            kt = kt + mub * (wp.float64(1.0) + wp.float64(1.0) / (sm * sm))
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
def k_en_from_erec(erec: wp.array3d(dtype=wp.float64), en: wp.array(dtype=wp.float64)):
    en[0] = erec[0, 0, 0]
    erec[0, 0, 0] = wp.float64(0.0)


def law_arrays(n_inst, tinst, d, law=0, eta=0.0, dd=0.0, et=None, hh=1.0, hs=1.0, hmu=None, ha=None):
    """Per-tet arrays of the law parameters from per-instance values (scalars broadcast). et None: E_t = E0 = sigma_p (1 / eps_p + eta)."""
    b = lambda v: np.broadcast_to(np.asarray(v, float), (n_inst,)).copy()
    lw = np.broadcast_to(np.asarray(law, int), (n_inst,)).copy(); eta_i, dd_i, hh_i, hs_i = b(eta), b(dd), b(hh), b(hs)
    if et is None:
        et_i = np.where(lw == 1, b(hmu) * (1.0 / b(ha) + eta_i), 0.0)
    else:
        et_i = b(et)
    mk = lambda a, dt: wp.array(a[tinst], dtype=dt, device=d)
    return dict(law=mk(lw.astype(np.int32), wp.int32), eta=mk(eta_i, wp.float64), dd=mk(dd_i, wp.float64), et=mk(et_i, wp.float64), hh=mk(hh_i, wp.float64),
                hs=mk(hs_i, wp.float64), wmax=wp.zeros(len(tinst), dtype=wp.float64, device=d), kap=wp.zeros(len(tinst), dtype=wp.float64, device=d), et_i=et_i)


def run_poke_v4(self, X0, tips, axes, V1=None, n_inst=1, tinst=None, ninst=None, off=None, mat=1, hmu=28909.2, ha=8.0, gterms=((0.3, 0.3),),
                taus=(0.003, 0.3), hlmin=0.05, E=None, nu=0.0, rad=0.010, length=0.19, mu_s=0.5, mu_side=0.0, mu_f=0.3, fps=30.0, kA=1.2e8, zeta=0.0,
                z_floor=0.0, gravity=9.81, settle=0.2, settle_damp=30.0, anchors=None, keep_anchor=False, rf=0.0, win=None, n_run=None, dt_target=0.0,
                margin=1.5, n_ms=10, ts=1.0, sub_cap=24, dt_fixed=None, sync_every=0, law=0, eta=0.0, dd=0.0, et=None, hh=1.0, hs=1.0):
    """s3_var.run_poke_v3 with k_tets_v4; law, eta, dd, et, hh, hs per instance (see the module notes). Poke run of n_inst instances. hmu, ha: per instance (scalar or length n_inst); gterms: Prony amplitudes per instance, (n_inst, nterm);
    taus: time constants (shared). mat 0: stable neo-Hookean of (E, nu) (all instances); 1-3: hyperfoam (see the module notes).
    Step: dt_target > 0: fixed, with selective mass scaling; dt_fixed: fixed, no mass scaling; else the stage 2 rule (per frame, global).
    X0: stacked start positions; V1: reference positions of one instance (anchors and rigid poses; default self.V)."""
    d = self.device; ne = len(self.T); nn = len(self.V)
    tinst = np.zeros(ne, np.int32) if tinst is None else np.asarray(tinst, np.int32); ninst = np.zeros(nn, np.int32) if ninst is None else np.asarray(ninst, np.int32)
    off = np.zeros((n_inst, 3)) if off is None else np.asarray(off, float); V1 = self.V if V1 is None else np.asarray(V1, float)
    hmu_i = np.broadcast_to(np.asarray(hmu, float), (n_inst,)).copy(); ha_i = np.broadcast_to(np.asarray(ha, float), (n_inst,)).copy()
    lw_i = np.broadcast_to(np.asarray(law, int), (n_inst,)); hmu_dt = np.where(lw_i == 1, 0.5 * hmu_i * (1.0 / ha_i + np.broadcast_to(np.asarray(eta, float), (n_inst,))), hmu_i)
    E = 2.0 * float(hmu_dt.max()) if E is None else E
    if mat == 0:
        mu, lam = DS.lame(E, nu); lnh = lam + mu; alpha = 1.0 + mu / lnh
    else:
        mu, lnh, alpha = 0.0, 0.0, 1.0
    fps_s = fps * ts; taus = [t / ts for t in taus]; settle_s = settle / ts; sdamp = settle_damp * ts
    dts = 0.4 * self.dt_stable(E, nu) if mat == 0 else 0.4 * self.alt / np.sqrt(2.0 * float(hmu_dt.max()) / self.rho)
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
    LA = law_arrays(n_inst, tinst, d, law, eta, dd, et, hh, hs, hmu_i, ha_i)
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
        wp.launch(k_tets_v4, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, mu_, lnh_, al_, nt, gt_w, dec, cf, Sprev, hist, f, jrun, jstep, jfr, ctr["gst"],
                                             mat, hm, hav, hl_, kmax, kte, tw, erec, ctr["kf"], re, LA["law"], LA["eta"], LA["dd"], LA["et"],
                                             LA["hh"], LA["hs"], LA["wmax"], LA["kap"], wp.float64(MUB[0])], device=d)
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
            dte = S2V.hf_dt(self, max(kt_prev, 2.0 * float(hmu_dt.max())))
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
                anchors=anc, Xanc=Xanc, failed=FAIL, et_inst=LA["et_i"], kap=LA["kap"].numpy(), wmax=LA["wmax"].numpy(), ts=ts, fps_sim=fps_s, nsub=nsub, wall=wall, Xend=x.numpy(), nidx=nidx, off=off, m_inst=m_inst)


def run_drop_v4(self, E, nu, terms, mu_f, c0, R0, v0, w0, n_frames, z_floor=0.0, g_eff=9.81, kdrag=0.0, fps=60.0, dt=2.5e-5, wc=2.0e4, diag=20,
                skin_frac=0.0, gvec=None, hooked=True, v_nodes=None, cmode=0, kA=None, zeta=0.0, mat=1, hmu=0.0, ha=2.0, hlmin=0.05, sub_cap=24, law=0, eta=0.0, dd=0.0, et=None, hh=1.0, hs=1.0,
                gterm_arr=None):
    """s2_var.run_drop_v2 (hooked path only) with k_tets_v4 (material law and hysteresis of law_arrays). DropSim.run line for line (hooked=False: production kernels) plus the stage 2 switches and per-substep records (columns of k_nodes_dv)."""
    d = self.device; mu, lam = DS.lame(E, nu); lnh = lam + mu; alpha = 1.0 + mu / lnh
    if cmode == 1:
        dt = min(dt, contact_dt(self, kA)[0])
    sub = int(np.ceil(1.0 / fps / dt)); dt = 1.0 / fps / sub; sub0 = sub
    assert dt < 0.5 * self.dt_stable(E, nu, skin_frac), "time step too large for this stiffness and mesh"
    assert dt * wc < 1.0 or cmode == 1
    terms = [(float(g), float(t)) for g, t in terms]; nt = len(terms)
    g, dec, cf = prony_arrays(terms, dt, d)
    ne = len(self.T); tz = np.zeros(ne, np.int32)
    LA = law_arrays(1, tz, d, law, eta, dd, et, hh, hs, hmu, ha)
    hm = wp.array(np.full(ne, float(hmu)), dtype=wp.float64, device=d); hav = wp.array(np.full(ne, float(ha)), dtype=wp.float64, device=d)
    tw = wp.array(tz, dtype=wp.int32, device=d); erec = wp.zeros((1, 1, 2), dtype=wp.float64, device=d); kte = wp.zeros(ne, dtype=wp.float64, device=d)
    gtw = wp.array(np.tile([t[0] for t in terms] or [0.0], (ne, 1)), dtype=wp.float64, device=d)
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
    nrow = (n_frames - 1) * sub0 * (sub_cap if mat >= 1 else 1)
    rec = wp.zeros((nrow, NREC_D), dtype=wp.float64, device=d)
    jrun = wp.array(np.full(ne, 1.0e9), dtype=wp.float64, device=d); jstep = wp.zeros(ne, dtype=wp.int32, device=d); jfr = wp.array(np.full(ne, 1.0e9), dtype=wp.float64, device=d)
    kmax = wp.zeros(1, dtype=wp.float64, device=d)
    JF = np.zeros((n_frames, ne), np.float32); JF[0] = 1.0; DTs = []
    step = 0; kt_prev = 0.0; CAP = [sub0]
    for k in range(1, n_frames):
        if mat >= 1 and kt_prev > 0:
            dtn = min(1.0 / fps / sub0, hf_dt(self, kt_prev))
            subn = int(np.ceil(1.0 / fps / dtn)); CAP[0] = max(CAP[0], subn)
            subn = min(subn, sub_cap * sub0)
            if subn != sub:
                sub = subn; dt = 1.0 / fps / sub; g, dec, cf = prony_arrays(terms, dt, d)
        if mat >= 1:
            kmax.zero_()
        if hooked:
            jfr.assign(np.full(ne, 1.0e9))
        for _ in range(sub):
            r_ = step % diag == 0
            if hooked:
                en.zero_()
                wp.launch(k_tets_v4, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, wp.float64(mu), wp.float64(lnh), wp.float64(alpha), nt, gtw, dec, cf,
                                                     Sprev, hist, f, jrun, jstep, jfr, step, mat, hm, hav, wp.float64(hlmin), kmax, kte, tw, erec, 0, 1,
                                                     LA["law"], LA["eta"], LA["dd"], LA["et"], LA["hh"], LA["hs"], LA["wmax"], LA["kap"], wp.float64(MUB[0])], device=d)
                wp.launch(k_en_from_erec, dim=1, inputs=[erec, en], device=d)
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
        if mat >= 1:
            kt_prev = float(kmax.numpy()[0])
        X[k] = x.numpy()
        if hooked:
            JF[k] = jfr.numpy()
    D = np.array(D)
    return dict(x=X, t=D[:, 0], e_el=D[:, 1], e_kin=D[:, 2], e_pen=D[:, 3], fn=D[:, 4], dt=dt, sub=sub0, rec=rec.numpy()[:step], M=float(mn.sum()),
                JF=JF, jrun=jrun.numpy(), jstep=jstep.numpy(), dts=np.array(DTs), sub_needed_max=CAP[0], sub_cap=sub_cap * sub0, kap=LA["kap"].numpy(), wmax=LA["wmax"].numpy())
