"""Stage 5 mechanics diagnostics of 5A.2 on archived runs (CPU, numpy only). Products: ~/r2s_pokeflex/stage5/out
    python s5_diag.py NAME TAKE [POKE ...]   out/diag5_NAME_T{n}.json from out/tk_NAME_T{n}.npz (default poke 3)
State: the node positions at the deepest stick frame of the poke (the archive keeps no other deformed frame), every instance (material) of the run.
Stress: equilibrium elastic stress (1 - g1 - g2) kappa P_el, kappa = 1 (loading at the deepest frame); Prony history is not archived.
  column      vertical force through the horizontal section 10 mm below the tip: Cauchy sigma_zz integrated over the plane-tet intersections,
              split at 12 mm from the stick axis (polygons subdivided into 16 sub-triangles per fan triangle for the split)
  table       normal reaction of the table: k_A x lumped rest area x penetration per surface node (the contact law of the runs); radial
              distribution about the axis-table point; coverage = nodes above 10 % of the largest pressure (area sum, equivalent radius)
  energy      strain energy sum_i w(l_i) V0 per tet, split by branch (l_i < 1 compression, >= 1 tension) and inside / outside 12 mm of the axis
  band        along the axis below the tip (0.5 mm samples): contiguous run with smallest principal stretch < 0.5 from the tip, thickness and
              number of distinct tets crossed
  ellipticity central-difference tangent dP/dF (delta 1e-6) of every deformed tet (a principal stretch off 1 by > 2 %), acoustic tensor
              Q_ik = A_ijkl n_j n_l on 200 Fibonacci directions of the hemisphere, smallest eigenvalue / E0; loading tangent (kappa = 1) and
              unloading tangent at W = Wmax (A + (1 - H) s / W P_el x P_el); volume fraction with min eig <= 0, its depth and radius
"""
import os, sys, json, numpy as np
HOME = os.path.expanduser("~/r2s_pokeflex"); S5 = HOME + "/stage5"; OUT = S5 + "/out"; OUT4 = HOME + "/stage4/out"
KA = 1.2e8; LMIN = 0.05; MASS = 0.140; G = 9.81; RCOL = 0.012; ZCUT = 0.010


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


def law_w(l, cd):
    """(w', w) per principal stretch, vectorised, as s4_var.law_eval (float64 branch), linear continuation of w' below LMIN."""
    l = np.asarray(l, float); ll = np.maximum(l, LMIN); t = l - ll
    if int(cd.get("law", 0)) == 0:
        mu, a = cd["hmu"], cd["ha"]; c = 2.0 * mu / a; p = ll ** (a - 2.0)
        d0 = c * (p * ll - 1.0 / ll); d2 = c * ((a - 1.0) * p + 1.0 / ll ** 2); w = c / a * (p * ll * ll - 1.0) - c * np.log(ll) + d0 * t + 0.5 * d2 * t * t
        return d0 + d2 * t, w, d2
    sp, ep, eta, dd = cd["hmu"], cd["ha"], cd.get("eta", 0.0), cd.get("dd", 0.0); et = cd.get("rt", 1.0) * sp * (1.0 / ep + eta)
    e = 1.0 - ll; ex = np.exp(-e / ep); q = 1.0 / ll
    p0 = -sp * ((1.0 - ex) + eta * e + dd * e * e * q); d2 = sp * (ex / ep + eta + dd * (2.0 * e - e * e) * q * q)
    wc = sp * (e - ep * (1.0 - ex) + 0.5 * eta * e * e + dd * (-e - 0.5 * e * e - np.log(ll))) + p0 * t + 0.5 * d2 * t * t
    lt = np.maximum(l, 1e-12); pt = 0.5 * et * (lt - 1.0 / lt); wt = 0.5 * et * (0.5 * (lt * lt - 1.0) - np.log(lt))
    ten = l >= 1.0
    return np.where(ten, pt, p0 + d2 * t), np.where(ten, wt, wc), np.where(ten, 0.5 * et * (1.0 + 1.0 / lt ** 2), d2)


def e0_of(cd):
    return 2.0 * cd["hmu"] if int(cd.get("law", 0)) == 0 else cd["hmu"] * (1.0 / cd["ha"] + cd.get("eta", 0.0))


def svd_signed(F):
    U, s, Vt = np.linalg.svd(F); V = np.transpose(Vt, (0, 2, 1)).copy(); U = U.copy()
    fu = np.linalg.det(U) < 0; U[fu, :, 2] *= -1; s[fu, 2] *= -1
    fv = np.linalg.det(V) < 0; V[fv, :, 2] *= -1; s[fv, 2] *= -1
    return U, s, V


def P_el(F, cd):
    U, s, V = svd_signed(F); wp_, w, _ = law_w(s, cd)
    return np.einsum("nij,nj,nkj->nik", U, wp_, V), s, w


def tangent(F, cd, d=1e-6):
    A = np.empty((len(F), 3, 3, 3, 3))
    for k in range(3):
        for l in range(3):
            Fp = F.copy(); Fp[:, k, l] += d; Fm = F.copy(); Fm[:, k, l] -= d
            A[:, :, :, k, l] = (P_el(Fp, cd)[0] - P_el(Fm, cd)[0]) / (2 * d)
    return A


SPECIAL = np.r_[np.eye(3), np.array([[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1], [1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]]) /
                np.linalg.norm([[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1], [1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]], axis=1)[:, None]]


def qbar_min(lam, cd, dirs, unload=False):
    """Exact counterpart of the FD route for a separable W = sum w(l_i): in the principal frames Q(n) is orthogonally similar to
    Qbar(m), m = V^T n, Qbar_aa = w''_a m_a^2 + sum_b!=a Abar_abab m_b^2, Qbar_ac = Abar_acca m_a m_c, Abar_abab = (l_a w'_a - l_b w'_b) / (l_a^2 - l_b^2),
    Abar_abba = (l_b w'_a - l_a w'_b) / (l_a^2 - l_b^2) (limits (w' + l w'') / 2l and (l w'' - w') / 2l at equal stretches); unloading at W = Wmax
    adds (1 - H) s / W (w'_a m_a)(w'_c m_c). Directions m: the 200 Fibonacci points plus the principal axes and the 10 principal-plane and
    body diagonals (where the vanishing shear moduli between two deeply compressed axes show up exactly)."""
    lam = np.asarray(lam, float); wp_, w, w2 = law_w(lam, cd); n = len(lam); S1 = np.zeros((n, 3, 3)); S2 = np.zeros((n, 3, 3)); dirs = np.r_[dirs, SPECIAL]
    for a in range(3):
        for b in range(3):
            if a == b:
                continue
            la, lb, wa, wb = lam[:, a], lam[:, b], wp_[:, a], wp_[:, b]; den = la * la - lb * lb; eq = np.abs(la - lb) < 1e-7 * np.maximum(la, 1e-12)
            dsafe = np.where(eq, 1.0, den)
            S1[:, a, b] = np.where(eq, (wa + la * w2[:, a]) / (2 * la), (la * wa - lb * wb) / dsafe)
            S2[:, a, b] = np.where(eq, (la * w2[:, a] - wa) / (2 * la), (lb * wa - la * wb) / dsafe)
    m2 = dirs ** 2; Q = np.zeros((n, len(dirs), 3, 3))
    for a in range(3):
        Q[:, :, a, a] = w2[:, a:a + 1] * m2[None, :, a] + sum(S1[:, a, b][:, None] * m2[None, :, b] for b in range(3) if b != a)
        for c in range(3):
            if c != a:
                Q[:, :, a, c] = S2[:, a, c][:, None] * (dirs[:, a] * dirs[:, c])[None]
    Q = 0.5 * (Q + np.swapaxes(Q, -1, -2))
    if unload:
        cf = (1.0 - cd["hh"]) * cd.get("hs", 1.0) / np.maximum(w.sum(1), 1e-12); pm = wp_[:, None, :] * dirs[None]; Q = Q + cf[:, None, None, None] * pm[..., :, None] * pm[..., None, :]
    return np.linalg.eigvalsh(Q)[..., 0].min(1)


def fib_hemi(n=200):
    i = np.arange(n) + 0.5; z = i / n; phi = np.pi * (1 + 5 ** 0.5) * i; r = np.sqrt(1 - z * z)
    return np.c_[r * np.cos(phi), r * np.sin(phi), z]


def min_acoustic(A, dirs, chunk=4000):
    """Smallest eigenvalue of Q_ik(n) = A_ijkl n_j n_l for every tet and direction (A[n, i, j, k, l] = dP_ij / dF_kl)."""
    NN = (dirs[:, :, None] * dirs[:, None, :]).reshape(len(dirs), 9); out = np.empty((len(A), len(dirs)))
    for a in range(0, len(A), chunk):
        B = np.ascontiguousarray(np.transpose(A[a:a + chunk], (0, 1, 3, 2, 4))).reshape(-1, 9, 9)          # (n, ik, jl)
        Q = np.transpose((B @ NN.T).reshape(-1, 3, 3, len(dirs)), (0, 3, 1, 2)); Q = 0.5 * (Q + np.swapaxes(Q, -1, -2))
        out[a:a + chunk] = np.linalg.eigvalsh(Q)[..., 0]
    return out


def node_area(V, tri, T):
    ta = 0.5 * np.linalg.norm(np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]]), axis=1); a = np.zeros(len(V)); np.add.at(a, tri.ravel(), np.repeat(ta / 3.0, 3))
    return a


def plane_cuts(X, T, z0):
    """Intersection polygons of the deformed tets with z = z0: list of (tet, (k, 3) points ordered around their centroid)."""
    Z = X[T][:, :, 2] - z0; cross = (Z.min(1) < 0) & (Z.max(1) > 0); out = []
    for e in np.nonzero(cross)[0]:
        P = X[T[e]]; z = Z[e]; pts = []
        for i in range(4):
            for j in range(i + 1, 4):
                if (z[i] < 0) != (z[j] < 0):
                    s = z[i] / (z[i] - z[j]); pts.append(P[i] + s * (P[j] - P[i]))
        pts = np.array(pts); c = pts.mean(0); ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]); out.append((e, pts[np.argsort(ang)]))
    return out


SUB = np.array([[(i + 1 / 3) / 4, (j + 1 / 3) / 4] for i in range(4) for j in range(4 - i)] + [[(i + 2 / 3) / 4, (j + 2 / 3) / 4] for i in range(3) for j in range(3 - i)])


def diag_one(V, T, tri, X, cd, tip, ax, F_stick, zf, rvol):
    Dm = np.transpose(V[T][:, 1:] - V[T][:, :1], (0, 2, 1)); Dmi = np.linalg.inv(Dm); V0 = np.abs(np.linalg.det(Dm)) / 6.0
    Ds = np.transpose(X[T][:, 1:] - X[T][:, :1], (0, 2, 1)); F = Ds @ Dmi; J = np.linalg.det(F)
    g = cd.get("g1", 0.4) + cd.get("g2", 0.05); P, lam, w = P_el(F, cd); Peq = (1.0 - g) * P
    sig = np.einsum("nij,nkj->nik", Peq, F) / J[:, None, None]
    cen = X[T].mean(1); v = cen - tip; h = v @ ax; rad = np.linalg.norm(v - h[:, None] * ax[None], axis=1)
    o = {}
    # column force through z0 = tip_z - 10 mm
    z0 = tip[2] - ZCUT; ca = tip + (z0 - tip[2]) / ax[2] * ax; Fin = Fall = 0.0
    for e, pts in plane_cuts(X, T, z0):
        for k in range(1, len(pts) - 1):
            a, b, c = pts[0], pts[k], pts[k + 1]; ar = 0.5 * abs(np.cross(b - a, c - a)[2])
            sp = a[None] + SUB[:, :1] * (b - a)[None] + SUB[:, 1:] * (c - a)[None]; fin = float((np.hypot(sp[:, 0] - ca[0], sp[:, 1] - ca[1]) <= RCOL).mean())
            f = -sig[e, 2, 2] * ar; Fall += f; Fin += f * fin
    above = cen[:, 2] > z0; W_above = MASS * G * V0[above].sum() / V0.sum()
    o["column"] = dict(z_plane_mm=1e3 * z0, F_plane_N=Fall, F_column_N=Fin, column_frac_of_plane=Fin / Fall if Fall else None, column_frac_of_stick=Fin / F_stick,
                       plane_over_stick_plus_weight_above=Fall / (F_stick + W_above), weight_above_N=W_above)
    # table reaction
    a = node_area(V, tri, T); pen = np.maximum(zf - X[:, 2], 0.0); p = KA * pen; fN = p * a; cf = tip + (zf - tip[2]) / ax[2] * ax
    rr = np.hypot(X[:, 0] - cf[0], X[:, 1] - cf[1]); m = p > 0.1 * p.max() if p.max() > 0 else np.zeros(len(p), bool); A_cov = a[m].sum()
    edges = np.arange(0, 0.1001, 0.01); ring = [dict(r0_mm=1e3 * lo, r1_mm=1e3 * hi, F_N=float(fN[(rr >= lo) & (rr < hi)].sum()),
                                                     p_mean_kPa=float(1e-3 * fN[(rr >= lo) & (rr < hi)].sum() / max(a[(rr >= lo) & (rr < hi) & (pen > 0)].sum(), 1e-12)))
                                                for lo, hi in zip(edges[:-1], edges[1:])]
    o["table"] = dict(sum_N=float(fN.sum()), stick_plus_weight_N=F_stick + MASS * G, ratio=float(fN.sum() / (F_stick + MASS * G)), p_max_kPa=1e-3 * float(p.max()),
                      coverage_area_cm2=1e4 * A_cov, coverage_radius_mm=1e3 * np.sqrt(A_cov / np.pi), contact_area_cm2=1e4 * a[pen > 0].sum(),
                      r_cov_max_mm=1e3 * float(rr[m].max()) if m.any() else None, rings=ring, mean_p_cov_kPa=1e-3 * float(fN[m].sum() / A_cov) if A_cov > 0 else None)
    # strain energy split
    comp = (w * (lam < 1.0)).sum(1) * V0; ten = (w * (lam >= 1.0)).sum(1) * V0; inc = rad <= RCOL
    o["energy"] = dict(total_J=float((comp + ten).sum()), comp_frac=float(comp.sum() / (comp + ten).sum()), tension_frac=float(ten.sum() / (comp + ten).sum()),
                       column_frac=float((comp + ten)[inc].sum() / (comp + ten).sum()), comp_in_J=float(comp[inc].sum()), comp_out_J=float(comp[~inc].sum()),
                       ten_in_J=float(ten[inc].sum()), ten_out_J=float(ten[~inc].sum()))
    # band below the tip
    near = np.nonzero((rad <= 0.015) & (h <= 0.002) & (h >= -0.08))[0]; Xt = X[T[near]]; Mi = np.linalg.inv(np.transpose(Xt[:, 1:] - Xt[:, :1], (0, 2, 1)))
    hs = np.arange(0.0005, 0.0805, 0.0005); lmin_s = np.full(len(hs), np.nan); tet_s = np.full(len(hs), -1)
    for i, hh in enumerate(hs):
        q = tip - hh * ax; b = np.einsum("nij,nj->ni", Mi, q[None] - Xt[:, 0]); bw = np.c_[1 - b.sum(1), b]; ins = np.nonzero(bw.min(1) >= -1e-9)[0]
        if len(ins):
            e = near[ins[0]]; tet_s[i] = e; lmin_s[i] = lam[e].min()
    first = np.nonzero(np.isfinite(lmin_s))[0]; run = []
    if len(first) and first[0] * 0.5 <= 3.0:
        for i in range(first[0], len(hs)):
            if np.isfinite(lmin_s[i]) and lmin_s[i] < 0.5:
                run.append(i)
            else:
                break
    o["band"] = dict(thickness_mm=0.5 * len(run), n_tets=int(len(set(tet_s[run].tolist()))) if run else 0, start_mm=float(hs[first[0]] * 1e3) if len(first) else None,
                     lmin_profile=[(float(1e3 * hs[i]), float(lmin_s[i])) for i in range(0, len(hs), 4)])
    # ellipticity
    dfm = np.nonzero(np.abs(lam - 1.0).max(1) > 0.02)[0]; E0 = e0_of(cd); dirs = fib_hemi(200); res = {}
    A = tangent(F[dfm], cd); qmin = min_acoustic(A, dirs).min(1) / E0; res["loading"] = qmin; res["loading_exact"] = qbar_min(lam[dfm], cd, dirs) / E0
    if cd.get("hh", 1.0) < 1.0:
        Pd = P[dfm]; W = w[dfm].sum(1); cfac = (1.0 - cd["hh"]) * cd.get("hs", 1.0) / np.maximum(W, 1e-12)
        Au = A + cfac[:, None, None, None, None] * np.einsum("nij,nkl->nijkl", Pd, Pd); res["unloading"] = min_acoustic(Au, dirs).min(1) / E0
        res["unloading_exact"] = qbar_min(lam[dfm], cd, dirs, unload=True) / E0
    o["ellipticity"] = {"n_deformed": int(len(dfm)), "deformed_vol_frac": float(V0[dfm].sum() / V0.sum())}
    for k_, q in res.items():
        neg = q <= 0.0; vneg = V0[dfm][neg].sum()
        o["ellipticity"][k_] = dict(min_over_E0=float(q.min()), p01_over_E0=float(np.percentile(q, 1)), vol_frac_nonpos=float(vneg / V0.sum()), n_nonpos=int(neg.sum()),
                                    vol_frac_le_1em4=float(V0[dfm][q <= 1e-4].sum() / V0.sum()),
                                    depth_mm_q=(np.percentile(-1e3 * h[dfm][neg], [10, 50, 90]).tolist() if neg.any() else None),
                                    radius_mm_q=(np.percentile(1e3 * rad[dfm][neg], [10, 50, 90]).tolist() if neg.any() else None),
                                    in_band_frac=(float(np.isin(dfm[neg], tet_s[run]).sum() / neg.sum()) if neg.any() and run else None),
                                    lmin_q=(np.percentile(lam[dfm][neg].min(1), [10, 50, 90]).tolist() if neg.any() else None))
    o["min_principal_q"] = np.percentile(lam.min(1)[rad <= RCOL], [1, 10, 50]).tolist()
    return o


if __name__ == "__main__":
    name, n = sys.argv[1], int(sys.argv[2]); pk = [int(x) for x in sys.argv[3:]] or [3]
    Z = np.load(f"{OUT}/tk_{name}_T{n}.npz"); key = str(Z["mesh"]); fn = f"{OUT}/mesh_{key}.npz" if os.path.exists(f"{OUT}/mesh_{key}.npz") else f"{OUT4}/mesh_{key}.npz"
    M = np.load(fn); V, T, tri = M["V"], M["T"], M["tri"]; cands = json.loads(str(Z["cands"])); f0 = int(Z["f0"]); runs = Z["runs"]; pnum = list(Z["pnum"]); res = dict(mesh=key, take=n, out={})
    for p in pk:
        j = pnum.index(p); i0, i1 = map(int, runs[j]); fr = np.arange(i0, i1 + 1); kdi = i0 + int(np.argmin(Z["tips"][fr - f0, 2])); tip = Z["tips"][kdi - f0]; ax = Z["axes"][kdi - f0]
        for k, cd in enumerate(cands):
            if 0 <= int(Z["failed"][k]) <= i1 - f0:
                res["out"][f"{cd['tag']}_p{p}"] = dict(failed=True); continue
            X = Z[f"Xkd_p{p}"][k].astype(float); Fs = float(Z["F"][k][kdi - f0, 2])
            o = diag_one(V, T, tri, X, cd, tip, ax, Fs, float(Z["zf"]), None); o.update(tag=cd["tag"], poke=p, frame=kdi, F_stick_N=Fs)
            res["out"][f"{cd['tag']}_p{p}"] = o
            print(key, cd["tag"], p, "| col/stick %.2f plane/(F+W) %.2f | table %.2f cov %.1f cm2 r %.1f mm | Ecol %.2f comp %.2f | band %.1f mm %d tets | ell L %.3g U %s" % (
                o["column"]["column_frac_of_stick"], o["column"]["plane_over_stick_plus_weight_above"], o["table"]["ratio"], o["table"]["coverage_area_cm2"],
                o["table"]["coverage_radius_mm"], o["energy"]["column_frac"], o["energy"]["comp_frac"], o["band"]["thickness_mm"], o["band"]["n_tets"],
                o["ellipticity"]["loading"]["vol_frac_nonpos"], o["ellipticity"].get("unloading", {}).get("vol_frac_nonpos")), flush=True)
    jdump(res, f"{OUT}/diag5_{name}_T{n}.json")
