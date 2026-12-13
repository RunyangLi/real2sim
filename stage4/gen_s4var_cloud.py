"""Builds stage4/s4_var.py: new tet kernel (separable foam + rate-independent hysteresis, hyperfoam as a special case) and the poke / drop
runners copied from s3_var.run_poke_v3 and s2_var.run_drop_v2 with the kernel swapped. Run locally; the output is pushed to the cloud."""
import inspect, re, sys
sys.path[:0] = ["."]
src3 = open(__import__("os").path.expanduser("~/r2s_pokeflex/stage3/s3_var.py")).read(); src2 = open(__import__("os").path.expanduser("~/r2s_pokeflex/stage2/s2_var.py")).read()


def grab(src, name):
    i = src.index(f"def {name}("); j = src.find("\n\n\n", i); return src[i:j if j > 0 else len(src)].rstrip()


HEAD = '''"""Stage 4 variant module (production code and stages 1-3 untouched; s2_var / s3_var helpers imported).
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
              hh: wp.array(dtype=wp.float64), hs: wp.array(dtype=wp.float64), wmax: wp.array(dtype=wp.float64), kap: wp.array(dtype=wp.float64)):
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
    psi = wp.float64(0.5) * mu * (wp.dot(f0, f0) + wp.dot(f1, f1) + wp.dot(f2, f2) - wp.float64(3.0)) + wp.float64(0.5) * lnh * (J - alpha) * (J - alpha) \\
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
            if W >= Wm:
                wmax[e] = W
            else:
                rr = wp.max(W / Wm, wp.float64(0.0))
                kp = wp.float64(1.0) - (wp.float64(1.0) - hh[e]) * (wp.float64(1.0) - wp.pow(rr, hs[e]))
                gq = (wp.float64(1.0) - hh[e]) * hs[e] * wp.pow(rr, hs[e] - wp.float64(1.0)) / Wm     # d kappa / dW
                kt = wp.max(kp * r0[1] + gq * r0[0] * r0[0], wp.max(kp * r1[1] + gq * r1[0] * r1[0], kp * r2[1] + gq * r2[0] * r2[0]))
                if W < wp.float64(0.02) * Wm:
                    wmax[e] = W
        kap[e] = kp
        Pe = U * wp.diag(wp.vec3d(kp * r0[0], kp * r1[0], kp * r2[0])) * wp.transpose(V)
        psi = kp * W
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


'''


def poke_runner():
    s = grab(src3, "run_poke_v3")
    s = s.replace("def run_poke_v3(self,", "def run_poke_v4(self,")
    s = s.replace("margin=1.5, n_ms=10, ts=1.0, sub_cap=24, dt_fixed=None, sync_every=0):",
                  "margin=1.5, n_ms=10, ts=1.0, sub_cap=24, dt_fixed=None, sync_every=0, law=0, eta=0.0, dd=0.0, et=None, hh=1.0, hs=1.0):")
    s = s.replace('    """Poke run of n_inst instances.', '    """s3_var.run_poke_v3 with k_tets_v4; law, eta, dd, et, hh, hs per instance (see the module notes). Poke run of n_inst instances.')
    s = s.replace("    hm = wp.array(hmu_i[tinst], dtype=wp.float64, device=d); hav = wp.array(ha_i[tinst], dtype=wp.float64, device=d)",
                  "    hm = wp.array(hmu_i[tinst], dtype=wp.float64, device=d); hav = wp.array(ha_i[tinst], dtype=wp.float64, device=d)\n"
                  "    LA = law_arrays(n_inst, tinst, d, law, eta, dd, et, hh, hs, hmu_i, ha_i)")
    s = s.replace("    hmu_i = np.broadcast_to(np.asarray(hmu, float), (n_inst,)).copy(); ha_i = np.broadcast_to(np.asarray(ha, float), (n_inst,)).copy()\n",
                  "    hmu_i = np.broadcast_to(np.asarray(hmu, float), (n_inst,)).copy(); ha_i = np.broadcast_to(np.asarray(ha, float), (n_inst,)).copy()\n"
                  "    lw_i = np.broadcast_to(np.asarray(law, int), (n_inst,)); hmu_dt = np.where(lw_i == 1, 0.5 * hmu_i * (1.0 / ha_i + np.broadcast_to(np.asarray(eta, float), (n_inst,))), hmu_i)\n", 1)
    s = s.replace("float(hmu_i.max())", "float(hmu_dt.max())")
    s = s.replace("        wp.launch(k_tets_v3, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, mu_, lnh_, al_, nt, gt_w, dec, cf, Sprev, hist, f, jrun, jstep, jfr, ctr[\"gst\"],\n"
                  "                                             mat, hm, hav, hl_, kmax, kte, tw, erec, ctr[\"kf\"], re], device=d)",
                  "        wp.launch(k_tets_v4, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, mu_, lnh_, al_, nt, gt_w, dec, cf, Sprev, hist, f, jrun, jstep, jfr, ctr[\"gst\"],\n"
                  "                                             mat, hm, hav, hl_, kmax, kte, tw, erec, ctr[\"kf\"], re, LA[\"law\"], LA[\"eta\"], LA[\"dd\"], LA[\"et\"],\n"
                  "                                             LA[\"hh\"], LA[\"hs\"], LA[\"wmax\"], LA[\"kap\"]], device=d)")
    s = s.replace("anchors=anc, Xanc=Xanc, failed=FAIL,", "anchors=anc, Xanc=Xanc, failed=FAIL, et_inst=LA[\"et_i\"], kap=LA[\"kap\"].numpy(), wmax=LA[\"wmax\"].numpy(),")
    assert "k_tets_v4" in s and "LA = law_arrays" in s and "et_inst" in s and "law=0, eta=0.0" in s and "hmu_dt" in s and "hmu_i.max()" not in s
    return s


def drop_runner():
    s = grab(src2, "run_drop_v2")
    s = s.replace("def run_drop_v2(self,", "def run_drop_v4(self,")
    s = s.replace("v_nodes=None, cmode=0, kA=None, zeta=0.0, mat=0, hmu=0.0, ha=2.0, hlmin=0.05, sub_cap=24):",
                  "v_nodes=None, cmode=0, kA=None, zeta=0.0, mat=1, hmu=0.0, ha=2.0, hlmin=0.05, sub_cap=24, law=0, eta=0.0, dd=0.0, et=None, hh=1.0, hs=1.0,\n"
                  "                gterm_arr=None):")
    s = s.replace('    """DropSim.run line for line', '    """s2_var.run_drop_v2 (hooked path only) with k_tets_v4 (material law and hysteresis of law_arrays). DropSim.run line for line')
    s = s.replace("    ne = len(self.T)\n", "    ne = len(self.T); tz = np.zeros(ne, np.int32)\n"
                  "    LA = law_arrays(1, tz, d, law, eta, dd, et, hh, hs, hmu, ha)\n"
                  "    hm = wp.array(np.full(ne, float(hmu)), dtype=wp.float64, device=d); hav = wp.array(np.full(ne, float(ha)), dtype=wp.float64, device=d)\n"
                  "    tw = wp.array(tz, dtype=wp.int32, device=d); erec = wp.zeros((1, 1, 2), dtype=wp.float64, device=d); kte = wp.zeros(ne, dtype=wp.float64, device=d)\n"
                  "    gtw = wp.array(np.tile([t[0] for t in terms] or [0.0], (ne, 1)), dtype=wp.float64, device=d)\n", 1)
    s = s.replace("                wp.launch(k_tets_v2, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, mu, lnh, alpha, nt, g, dec, cf, Sprev, hist, f, en, jrun, jstep, jfr, step,\n"
                  "                                                     mat, wp.float64(hmu), wp.float64(ha), wp.float64(hlmin), kmax], device=d)",
                  "                wp.launch(k_tets_v4, dim=ne, inputs=[x, self.tets, self.Dmi, self.wvol, wp.float64(mu), wp.float64(lnh), wp.float64(alpha), nt, gtw, dec, cf,\n"
                  "                                                     Sprev, hist, f, jrun, jstep, jfr, step, mat, hm, hav, wp.float64(hlmin), kmax, kte, tw, erec, 0, 1,\n"
                  "                                                     LA[\"law\"], LA[\"eta\"], LA[\"dd\"], LA[\"et\"], LA[\"hh\"], LA[\"hs\"], LA[\"wmax\"], LA[\"kap\"]], device=d)\n"
                  "                wp.launch(k_en_from_erec, dim=1, inputs=[erec, en], device=d)")
    s = s.replace("        if mat == 1 and kt_prev > 0:", "        if mat >= 1 and kt_prev > 0:").replace("        if mat == 1:\n            kmax.zero_()", "        if mat >= 1:\n            kmax.zero_()")
    s = s.replace("        if mat == 1:\n            kt_prev = float(kmax.numpy()[0])", "        if mat >= 1:\n            kt_prev = float(kmax.numpy()[0])")
    s = s.replace("nrow = (n_frames - 1) * sub0 * (sub_cap if mat == 1 else 1)", "nrow = (n_frames - 1) * sub0 * (sub_cap if mat >= 1 else 1)")
    s = s.replace("sub_needed_max=CAP[0], sub_cap=sub_cap * sub0)", "sub_needed_max=CAP[0], sub_cap=sub_cap * sub0, kap=LA[\"kap\"].numpy(), wmax=LA[\"wmax\"].numpy())")
    assert "k_tets_v4" in s and "k_en_from_erec" in s and "kap=LA" in s and "if mat >= 1:\n            kmax.zero_()" in s
    return s


out = HEAD + poke_runner() + "\n\n\n" + drop_runner() + "\n"
open("s4_var.py", "w").write(out); print(len(out))
