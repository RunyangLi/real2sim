"""vbd0 numpy reference of the implicit step model (small meshes): residual, exact tangent, history maps, IFT adjoint.
Used to verify the formulas by finite differences and as the reference for the Warp implementation (v_vbd.py).

Step model (one implicit Euler step, x2 = x_{n-1}, x1 = x_n, unknown x = x_{n+1}, step h):
  R(x) = m[(x - 2 x1 + x2)/h^2 + damp (x - x1)/h - g] - f_el(x; B, Wm) - f_con(x; pose_{n+1}) - f_fr(x; x1, pose_n) = 0
  elastic: separable foam law per principal stretch (s4_var.sf_d), hysteresis factor kappa(W / Wm) with Wm of the previous step end,
           one Prony branch (g, tau) on the reduced stress S = C^T Pe / max(J, 0.1):  P = (1 + g (cf - 1) J / Jc) Pe + g F B,
           B+ = dec B + cf (dec - 1) S(x+)     (B = dec hist - cf Sprev of the explicit code; same recurrence),
           Wm+ = W if W >= Wm or W < 0.02 Wm else Wm.
  contact: penalty kA * node area; floor z < zf; stick cylinder (end face normal -ax, side radial; same class rule as k_nodes_pv3, rf = 0).
  friction: lagged (normal force and normal of the previous step end), smoothed Coulomb in the step displacement relative to the stick:
           f = -mu N f1(|u|) u/|u|, u = Pt (x - x1 - h vs), f1(y) = 2y/e - y^2/e^2 (y < e), 1 otherwise, e = eps_v h. Floor mu_f, end face mu_s, side none.
"""
import numpy as np, scipy.sparse as sps, scipy.sparse.linalg as spl

PAIRS = ((0, 1), (0, 2), (1, 2))


# ------------------------------------------------------------------------------------------------------------------ geometry
def boundary(T):
    f = np.concatenate([T[:, [1, 2, 3]], T[:, [0, 3, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 1]]]); key = np.sort(f, 1)
    _, idx, cnt = np.unique(key, axis=0, return_index=True, return_counts=True); return f[idx[cnt == 1]]


def geom(V, T, tri, mass):
    """Rest-geometry quantities (all functions of V): Dmi, vol, gradient vectors b (ne, 4, 3), lumped masses, contact areas."""
    Dm = np.transpose(V[T[:, 1:]] - V[T[:, :1]], (0, 2, 1)); vol = np.linalg.det(Dm) / 6.0; Dmi = np.linalg.inv(Dm)
    b = np.zeros((len(T), 4, 3)); b[:, 1:] = Dmi; b[:, 0] = -Dmi.sum(1)
    rho = mass / vol.sum(); m = np.zeros(len(V)); np.add.at(m, T.ravel(), np.repeat(rho * vol / 4.0, 4))
    ta = 0.5 * np.linalg.norm(np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]]), axis=1)
    a = np.zeros(len(V)); np.add.at(a, tri.ravel(), np.repeat(ta / 3.0, 3))
    nv = np.zeros(len(V)); np.add.at(nv, T.ravel(), np.repeat(vol / 4.0, 4)); off = a <= 0.0; a[off] = nv[off] ** (2.0 / 3.0)
    return dict(T=T, Dmi=Dmi, vol=vol, b=b, m=m, area=a, n=len(V))


# ------------------------------------------------------------------------------------------------------------------ constitutive law
def law(l, sp, ep, eta, dd, et, lmin):
    """(w', w'', w) of s4_var.sf_d, vectorised."""
    t = l >= 1.0; lt = np.where(t, l, 1.0); il = 1.0 / lt
    w1t = 0.5 * et * (lt - il); w2t = 0.5 * et * (1.0 + il * il); wt = 0.5 * et * (0.5 * (lt * lt - 1.0) - np.log(lt))
    lc = np.where(t, 1.0, l); ll = np.maximum(lc, lmin); e = 1.0 - ll; ex = np.exp(-e / ep); q = 1.0 / ll
    p0 = -sp * ((1.0 - ex) + eta * e + dd * e * e * q); d2 = sp * (ex / ep + eta + dd * (2.0 * e - e * e) * q * q); tt = lc - ll
    wc = sp * (e - ep * (1.0 - ex) + 0.5 * eta * e * e + dd * (-e - 0.5 * e * e - np.log(ll))) + p0 * tt + 0.5 * d2 * tt * tt
    return np.where(t, w1t, p0 + d2 * tt), np.where(t, w2t, d2), np.where(t, wt, wc)


def svd_rv(F):
    """Rotation-variant SVD: U, V proper rotations, the smallest singular value carries the sign of det F."""
    U, s, Vt = np.linalg.svd(F); V = np.swapaxes(Vt, 1, 2).copy(); U = U.copy(); s = s.copy()
    du = np.linalg.det(U) < 0; U[du, :, 2] *= -1; s[du, 2] *= -1
    dv = np.linalg.det(V) < 0; V[dv, :, 2] *= -1; s[dv, 2] *= -1
    return U, s, V


def cof(F):
    f0, f1, f2 = F[:, :, 0], F[:, :, 1], F[:, :, 2]
    return np.stack([np.cross(f1, f2), np.cross(f2, f0), np.cross(f0, f1)], axis=2)


def cof_adj(F, G):
    """Adjoint of dC = cof'(F)[dF]:  G : dC = cof_adj(F, G) : dF."""
    f0, f1, f2 = F[:, :, 0], F[:, :, 1], F[:, :, 2]; g0, g1, g2 = G[:, :, 0], G[:, :, 1], G[:, :, 2]
    return np.stack([np.cross(g1, f2) + np.cross(f1, g2), np.cross(f2, g0) + np.cross(g2, f0), np.cross(g0, f1) + np.cross(f0, g1)], axis=2)


def dcof(F, dF):
    f0, f1, f2 = F[:, :, 0], F[:, :, 1], F[:, :, 2]; d0, d1, d2 = dF[:, :, 0], dF[:, :, 1], dF[:, :, 2]
    return np.stack([np.cross(d1, f2) + np.cross(f1, d2), np.cross(d2, f0) + np.cross(f2, d0), np.cross(d0, f1) + np.cross(f0, d1)], axis=2)


def rJ_of(x, G, jc=0.1):
    """Clamp factor J / max(J, 0.1) of the state x (used lagged: evaluated at the previous step end), with C and J."""
    T = G["T"]; F = np.transpose(x[T[:, 1:]] - x[T[:, :1]], (0, 2, 1)) @ G["Dmi"]; C = cof(F); J = np.einsum("ei,ei->e", F[:, :, 0], C[:, :, 0])
    return J / np.maximum(J, jc), C, J


def elem(x, G, mat, B, Wm, h, rJ):
    """Element state at node positions x with history (B, Wm) and the lagged clamp factor rJ."""
    T = G["T"]; Ds = np.transpose(x[T[:, 1:]] - x[T[:, :1]], (0, 2, 1)); F = Ds @ G["Dmi"]
    U, s, V = svd_rv(F); et = mat["rt"] * mat["sp"] * (1.0 / mat["ep"] + mat["eta"])
    w1, w2, w = law(s, mat["sp"], mat["ep"], mat["eta"], mat["dd"], et, mat["lmin"]); W = w.sum(1)
    load = (W >= Wm) | (Wm <= 0.0); Wms = np.where(load, 1.0, Wm); r = np.maximum(W / Wms, 0.0); H = mat["H"]; hs = mat["s"]
    kap = np.where(load, 1.0, 1.0 - (1.0 - H) * (1.0 - r ** hs)); dkap = np.where(load, 0.0, (1.0 - H) * hs * r ** (hs - 1.0) / Wms)
    dkap_m = -dkap * r                                                                                  # d kappa / d Wm
    ls = np.zeros((len(T), 3)); la = np.zeros((len(T), 3))
    for k, (i, j) in enumerate(PAIRS):
        d = s[:, i] - s[:, j]; ok = np.abs(d) > 1e-7; ls[:, k] = np.where(ok, (w1[:, i] - w1[:, j]) / np.where(ok, d, 1.0), 0.5 * (w2[:, i] + w2[:, j]))
        a = s[:, i] + s[:, j]; a = np.where(np.abs(a) > 1e-6, a, np.where(a >= 0, 1e-6, -1e-6)); la[:, k] = (w1[:, i] + w1[:, j]) / a
    P0 = np.einsum("eik,ek,ejk->eij", U, w1, V); Pe = kap[:, None, None] * P0
    C = cof(F); J = np.einsum("ei,ei->e", F[:, :, 0], C[:, :, 0]); Jc = np.maximum(J, mat.get("jc", 0.1))
    S = np.swapaxes(C, 1, 2) @ Pe / Jc[:, None, None]
    g = mat["g1"]; dec = np.exp(-h / mat["tau"]); cf = (1.0 - dec) / (h / mat["tau"]); al = 1.0 + g * (cf - 1.0) * rJ
    P = al[:, None, None] * Pe + g * F @ B
    return dict(F=F, U=U, s=s, V=V, w1=w1, w2=w2, W=W, kap=kap, dkap=dkap, dkap_m=dkap_m, ls=ls, la=la, P0=P0, Pe=Pe, C=C, J=J, Jc=Jc, S=S, al=al, P=P,
                g=g, dec=dec, cf=cf, load=load, B=B, Wm=Wm, jc=mat.get("jc", 0.1))


def tang0(E, Gm, psd=False):
    """dP0 = T0[Gm] (analytic eigensystem of the separable energy); psd: eigenvalues clamped at zero."""
    M = np.swapaxes(E["U"], 1, 2) @ Gm @ E["V"]; D = np.zeros_like(M); w2, ls, la = E["w2"], E["ls"], E["la"]
    if psd:
        w2, ls, la = np.maximum(w2, 0), np.maximum(ls, 0), np.maximum(la, 0)
    for i in range(3):
        D[:, i, i] = w2[:, i] * M[:, i, i]
    for k, (i, j) in enumerate(PAIRS):
        a = M[:, i, j] + M[:, j, i]; d = M[:, i, j] - M[:, j, i]
        D[:, i, j] = 0.5 * (ls[:, k] * a + la[:, k] * d); D[:, j, i] = 0.5 * (ls[:, k] * a - la[:, k] * d)
    return E["U"] @ D @ np.swapaxes(E["V"], 1, 2)


def dPe(E, Gm, psd=False):
    return E["kap"][:, None, None] * tang0(E, Gm, psd) + (E["dkap"] * np.einsum("eij,eij->e", E["P0"], Gm))[:, None, None] * E["P0"]


def dP(E, Gm, psd=False):
    """Exact tangent of the total first Piola stress at fixed history (psd: projected elastic part only, used as a fallback search direction)."""
    if psd:
        return E["al"][:, None, None] * dPe(E, Gm, True)
    return E["al"][:, None, None] * dPe(E, Gm) + E["g"] * Gm @ E["B"]


def f_el(E, G):
    f = np.zeros((G["n"], 3)); fe = -G["vol"][:, None, None] * np.einsum("eij,eaj->eai", E["P"], G["b"]); np.add.at(f, G["T"], fe); return f


def K_el(E, G, psd=False):
    """Exact sparse d(-f_el)/dx."""
    ne = len(G["T"]); Ke = np.zeros((ne, 4, 3, 4, 3))
    for c in range(4):
        for k in range(3):
            Gm = np.zeros((ne, 3, 3)); Gm[:, k, :] = G["b"][:, c]
            Ke[:, :, :, c, k] = G["vol"][:, None, None] * np.einsum("eij,eaj->eai", dP(E, Gm, psd), G["b"])
    dof = (3 * G["T"][:, :, None] + np.arange(3)).reshape(ne, 12); row = np.repeat(dof[:, :, None], 12, 2); col = np.repeat(dof[:, None, :], 12, 1)
    return sps.csr_matrix((Ke.reshape(ne, 12, 12).ravel(), (row.ravel(), col.ravel())), shape=(3 * G["n"], 3 * G["n"]))


def lam_mat(G, lam):
    """Lambda = sum_a lam_a (x) b_a per element."""
    return np.einsum("eai,eaj->eij", lam[G["T"]], G["b"])


def scat(G, Gm):
    """Node vector sum_e Gm_e b_a (transpose of lam_mat)."""
    out = np.zeros((G["n"], 3)); np.add.at(out, G["T"], np.einsum("eij,eaj->eai", Gm, G["b"])); return out


def S_vjp(E, beta):
    """(dS/dF)^T beta as an element matrix, and (dS/dWm)^T beta."""
    Cb = E["C"] @ beta / E["Jc"][:, None, None]
    G1 = dPe(E, Cb) + cof_adj(E["F"], E["Pe"] @ np.swapaxes(beta, 1, 2) / E["Jc"][:, None, None])
    bs = np.einsum("eij,eij->e", beta, E["S"]); G1 = G1 - np.where(E["J"] > E["jc"], bs / E["Jc"], 0.0)[:, None, None] * E["C"]
    return G1, E["dkap_m"] * np.einsum("eij,eij->e", Cb, E["P0"])


def hist_update(E):
    Bn = E["dec"] * E["B"] + E["cf"] * (E["dec"] - 1.0) * E["S"]; W, Wm = E["W"], E["Wm"]; sw = (W >= Wm) | (W < 0.02 * Wm)
    return Bn, np.where(sw, W, Wm), sw


# ------------------------------------------------------------------------------------------------------------------ contact and friction
def contact(x, G, cp, tip, ax):
    """Penalty contact at the pose (tip, ax). Returns node force, node tangent d(-f)/dx, the stick part of both, and the lag data."""
    n = len(x); k = cp["kA"] * G["area"]; f = np.zeros((n, 3)); K = np.zeros((n, 3, 3)); I = np.eye(3)
    pen = cp["zf"] - x[:, 2]; af = pen > 0; f[af, 2] = k[af] * pen[af]; K[af, 2, 2] = k[af]
    q = x - tip; hh = q @ ax; rv = q - hh[:, None] * ax; d = np.linalg.norm(rv, axis=1); ins = (hh > 0) & (hh < cp["length"]) & (d < cp["rad"])
    pr = cp["rad"] - d; side = ins & (pr < hh) & (d > 1e-9); end = ins & ~side
    fs = np.zeros((n, 3)); Ks = np.zeros((n, 3, 3))
    fs[end] = -(k[end] * hh[end])[:, None] * ax; Ks[end] = k[end, None, None] * np.outer(ax, ax)
    rh = rv[side] / d[side, None]; fs[side] = (k[side] * pr[side])[:, None] * rh
    rr = rh[:, :, None] * rh[:, None, :]; Ks[side] = k[side, None, None] * rr - (k[side] * pr[side] / d[side])[:, None, None] * (I - np.outer(ax, ax) - rr)
    lag = dict(af=af, Nf=np.where(af, k * pen, 0.0), end=end, Ne=np.where(end, k * hh, 0.0), ax=ax.copy(), k=k)
    return f + fs, K + Ks, fs, Ks, lag


def fric1(u, eps):
    y = np.linalg.norm(u, axis=1); sm = y < eps; ys = np.where(sm, 1.0, y)
    g = np.where(sm, 2.0 / eps - y / eps ** 2, 1.0 / ys); gp_y = np.where(sm, -1.0 / eps ** 2 / np.where(y > 0, y, 1.0) * (y > 0), -1.0 / ys ** 3)   # g'(y)/y
    return g, gp_y


def friction(x, x1, lag, cp, vs, h):
    """Lagged smoothed Coulomb friction. Returns force, d(-f)/dx, d(-f)/dx1 (node 3x3), and the end-face (stick) parts of the three."""
    n = len(x); I = np.eye(3); eps = cp["eps_v"] * h; out = []
    for act, N, nrm, mu, v, dN in ((lag["af"], lag["Nf"], np.array([0.0, 0.0, 1.0]), cp["mu_f"], np.zeros(3), -lag["k"][:, None] * np.array([0.0, 0.0, 1.0])),
                                    (lag["end"], lag["Ne"], -lag["ax"], cp["mu_s"], vs, lag["k"][:, None] * lag["ax"])):
        Pt = I - np.outer(nrm, nrm); u = (x - x1 - h * v) @ Pt; g, gpy = fric1(u, eps); c = np.where(act, mu * N, 0.0)
        f = -(c * g)[:, None] * u; K = c[:, None, None] * (g[:, None, None] * Pt + gpy[:, None, None] * u[:, :, None] * u[:, None, :])
        K1 = -K + np.where(act, mu * g, 0.0)[:, None, None] * u[:, :, None] * dN[:, None, :]
        out.append((f, K, K1))
    (ff, Kf, K1f), (fe, Ke, K1e) = out
    return ff + fe, Kf + Ke, K1f + K1e, fe, Ke, K1e


# ------------------------------------------------------------------------------------------------------------------ problem and step
class Problem:
    """theta -> everything a step needs. Parameters (dict th): sig_eq, ep, H, s, g1, sx, sz, rod (axial shift of the stick), zf (table height)."""

    def __init__(self, V, T, tri, mass, R0, t0, tips, axes, sub, fps=30.0, settle=0.2, settle_damp=30.0, base=None, cp=None):
        self.V, self.T, self.tri, self.mass, self.R0, self.t0 = V, T, tri, mass, R0, t0
        self.tips, self.axes, self.sub, self.fps = np.asarray(tips, float), np.asarray(axes, float), sub, fps
        self.h = 1.0 / fps / sub; self.ns = int(round(settle / self.h)); self.settle_damp = settle_damp; self.nf = len(tips)
        self.base = dict(eta=1.0, dd=1.0, rt=1.0, lmin=0.05, tau=0.003); self.base.update(base or {})
        self.cp0 = dict(kA=1.2e8, rad=0.010, length=0.19, mu_s=0.5, mu_f=0.3, eps_v=1e-3, grav=9.81); self.cp0.update(cp or {})
        self.N = self.ns + (self.nf - 1) * sub                                                         # number of steps

    def build(self, th):
        Vs = self.V * np.array([th["sx"], 1.0, th["sz"]]); G = geom(Vs, self.T, self.tri, self.mass)
        mat = dict(self.base, sp=th["sig_eq"] / (1.0 - th["g1"]), ep=th["ep"], H=th["H"], s=th["s"], g1=th["g1"])
        X0 = Vs @ self.R0.T + self.t0; X0[:, 2] += th["zf"] - X0[:, 2].min() + th.get("dz0", 0.0); cp = dict(self.cp0, zf=th["zf"] + th.get("dzf", 0.0))
        return G, mat, cp, X0

    def pose(self, k, th):
        """Stick pose at the END of step k (k = 0: start), stick velocity and damping of step k."""
        if k <= self.ns:
            return self.tips[0] + th["rod"] * self.axes[0], self.axes[0], np.zeros(3), self.settle_damp
        j = k - self.ns - 1; fr = j // self.sub + 1; w = (j % self.sub + 1) / self.sub
        ax = (1 - w) * self.axes[fr - 1] + w * self.axes[fr]; ax = ax / np.linalg.norm(ax)
        tp = (1 - w) * (self.tips[fr - 1] + th["rod"] * self.axes[fr - 1]) + w * (self.tips[fr] + th["rod"] * self.axes[fr])
        vs = ((self.tips[fr] + th["rod"] * self.axes[fr]) - (self.tips[fr - 1] + th["rod"] * self.axes[fr - 1])) * self.fps
        return tp, ax, vs, 0.0

    def frame_of(self, k):
        return 0 if k <= self.ns else (k - self.ns - 1) // self.sub + 1


def step_eval(pb, th, bld, k, x, x1, x2, B, Wm, want_K=False, psd=False):
    """Residual of step k at x (and everything derived). bld = pb.build(th)."""
    G, mat, cp, _ = bld; h = pb.h; tp, ax, vs, damp = pb.pose(k, th); tp1, ax1, _, _ = pb.pose(k - 1, th)
    rJ, C1, J1 = rJ_of(x1, G, mat.get("jc", 0.1)); E = elem(x, G, mat, B, Wm, h, rJ); E["C1"] = C1; E["J1"] = J1; fe = f_el(E, G); fc, Kc, fs, Ks, lag = contact(x, G, cp, tp, ax)
    lag1 = contact(x1, G, cp, tp1, ax1)[4]
    if k == 1:                                                                                         # no friction in the first step (start placement sits exactly at pen = 0)
        lag1 = dict(lag1, af=np.zeros(len(x), bool), end=np.zeros(len(x), bool))
    ff, Kf, K1f, ffe, Kfe, K1fe = friction(x, x1, lag1, cp, vs, h)
    m = G["m"][:, None]; gv = np.array([0.0, 0.0, -cp["grav"]])
    R = m * ((x - 2 * x1 + x2) / h ** 2 + damp * (x - x1) / h - gv) - fe - fc - ff
    out = dict(R=R, E=E, Fs=-(fs + ffe).sum(0), Ks=Ks + Kfe, K1s=K1fe, K1f=K1f, m=G["m"], damp=damp, G=G)
    if want_K:
        n = G["n"]; d0 = np.repeat(G["m"] * (1.0 / h ** 2 + damp / h), 3)
        blk = Kc + Kf; dof = 3 * np.arange(n)[:, None] + np.arange(3); row = np.repeat(dof[:, :, None], 3, 2); col = np.repeat(dof[:, None, :], 3, 1)
        out["K"] = (K_el(E, G, psd) + sps.csr_matrix((blk.ravel(), (row.ravel(), col.ravel())), shape=(3 * n, 3 * n)) + sps.diags(d0)).tocsc()
    return out


def step_energy(pb, th, bld, k, x, x1, x2, B, Wm):
    """Incremental potential of step k (exact for J >= 0.1; used for the line search only)."""
    G, mat, cp, _ = bld; h = pb.h; tp, ax, vs, damp = pb.pose(k, th); tp1, ax1, _, _ = pb.pose(k - 1, th); E = elem(x, G, mat, B, Wm, h, rJ_of(x1, G, mat.get("jc", 0.1))[0]); m = G["m"]
    y = 2 * x1 - x2; Pi = (m * ((x - y) ** 2).sum(1)).sum() / (2 * h * h) + damp * (m * ((x - x1) ** 2).sum(1)).sum() / (2 * h) + cp["grav"] * (m * x[:, 2]).sum()
    W, H, hs = E["W"], mat["H"], mat["s"]; Wms = np.where(E["load"], 1.0, Wm); r = np.maximum(W / Wms, 0.0)
    Phi = np.where(E["load"], W - Wm + Wm * (H + (1 - H) / (hs + 1)), H * W + (1 - H) * W * r ** hs / (hs + 1))
    al = E["al"]; FtF = np.swapaxes(E["F"], 1, 2) @ E["F"]
    Pi += (G["vol"] * (al * Phi + 0.5 * E["g"] * np.einsum("eij,eij->e", B, FtF))).sum()
    kk = cp["kA"] * G["area"]; pen = np.maximum(cp["zf"] - x[:, 2], 0.0); Pi += 0.5 * (kk * pen ** 2).sum()
    q = x - tp; hh = q @ ax; rv = q - hh[:, None] * ax; d = np.linalg.norm(rv, axis=1); ins = (hh > 0) & (hh < cp["length"]) & (d < cp["rad"])
    pe = np.where(ins, np.minimum(hh, cp["rad"] - d), 0.0); Pi += 0.5 * (kk * pe ** 2).sum()
    lag = contact(x1, G, cp, tp1, ax1)[4]; eps = cp["eps_v"] * h; I = np.eye(3)
    if k > 1:
        for act, N, nrm, mu, v in ((lag["af"], lag["Nf"], np.array([0.0, 0.0, 1.0]), cp["mu_f"], np.zeros(3)), (lag["end"], lag["Ne"], -lag["ax"], cp["mu_s"], vs)):
            u = (x - x1 - h * v) @ (I - np.outer(nrm, nrm)); yy = np.linalg.norm(u, axis=1)
            Pi += (np.where(act, mu * N, 0.0) * np.where(yy < eps, yy ** 2 / eps - yy ** 3 / (3 * eps ** 2), yy - eps / 3)).sum()
    return Pi


def solve_step(pb, th, bld, k, x1, x2, B, Wm, tol=1e-10, itmax=200):
    x = 2 * x1 - x2 if k > 1 else x1.copy(); nrm0 = None
    for it in range(itmax):
        o = step_eval(pb, th, bld, k, x, x1, x2, B, Wm, want_K=True); r = np.linalg.norm(o["R"])
        ref = np.linalg.norm(o["m"] * pb.cp0["grav"]) + np.linalg.norm(f_el(o["E"], o["G"]))
        if r <= tol * ref:
            return x, o, it
        P0 = step_energy(pb, th, bld, k, x, x1, x2, B, Wm)
        for psd in (False, True):                                                                      # exact Newton; projected tangent when no descent
            Km = o["K"] if not psd else step_eval(pb, th, bld, k, x, x1, x2, B, Wm, want_K=True, psd=True)["K"]
            dx = -spl.spsolve(Km, o["R"].ravel()).reshape(-1, 3); a = 1.0; slope = (o["R"] * dx).sum()
            if slope >= 0:
                a = 0.0; continue
            while a > 1e-6:
                if step_energy(pb, th, bld, k, x + a * dx, x1, x2, B, Wm) <= P0 + 1e-4 * a * slope + 1e-14 * abs(P0):
                    break
                a *= 0.5
            if a > 1e-6:
                break
        x = x + a * dx
        if a <= 1e-6 and r <= 1e-7 * ref:                                                              # round-off floor
            return x, o, it
    if r <= 1e-7 * ref:
        return x, o, it
    raise RuntimeError(f"step {k}: Newton did not converge (res {r:.3e} ref {ref:.3e})")


def forward(pb, th, keep=True, tol=1e-10):
    bld = pb.build(th); X0 = bld[3]; ne = len(pb.T); xs = [X0, X0]; Bs = [np.zeros((ne, 3, 3))]; Wms = [np.zeros(ne)]; Fs = np.zeros((pb.N + 1, 3)); its = []
    for k in range(1, pb.N + 1):
        x, o, it = solve_step(pb, th, bld, k, xs[-1], xs[-2], Bs[-1], Wms[-1], tol); its.append(it)
        Bn, Wn, _ = hist_update(o["E"]); xs.append(x); Bs.append(Bn); Wms.append(Wn); Fs[k] = o["Fs"]
    return dict(xs=xs, Bs=Bs, Wms=Wms, Fs=Fs, its=np.array(its), th=dict(th))       # xs[j] = x_{j-1}: xs[0] = x_{-1}, xs[1] = x_0


def frame_forces(pb, Fs):
    F = np.zeros((pb.nf, 3))
    for f in range(1, pb.nf):
        k0 = pb.ns + (f - 1) * pb.sub + 1; F[f] = Fs[k0:k0 + pb.sub].mean(0)
    return F


# ------------------------------------------------------------------------------------------------------------------ loss and adjoint
def loss_parts(pb, obs, F, xframes, th):
    """L = wF sum_f |F_f(t + dt_off) - Fobs_f|^2 + wS sum_(f, i in set_f) (n_i . (x_i - p_i))^2. F shifted in time by linear interpolation."""
    d = th.get("toff", 0.0) * pb.fps; Fi = F.copy()
    if d != 0.0:
        Fp = np.concatenate([F[1:], F[-1:]]); Fm = np.concatenate([F[:1], F[:-1]]); Fi = F + (d * (Fp - F) if d > 0 else -d * (Fm - F))
    rF = Fi - obs["F"]; rF[0] = 0.0; L = obs["wF"] * (rF ** 2).sum(); rs = {}
    for f, (idx, p, nrm) in obs["surf"].items():
        rs[f] = np.einsum("ij,ij->i", nrm, xframes[f][idx] - p); L += obs["wS"] * (rs[f] ** 2).sum()
    return L, rF, rs


def run_loss(pb, th, obs, tol=1e-10):
    r = forward(pb, th, tol=tol); F = frame_forces(pb, r["Fs"]); xf = {f: r["xs"][1 + pb.ns + f * pb.sub] for f in obs["surf"]}
    return loss_parts(pb, obs, F, xf, th)[0], r, F


def adjoint(pb, th, obs, r, dth=None):
    """IFT adjoint over the stored trajectory r. Returns dL/dtheta (dict) for the keys of dth (key -> central-difference step of the frozen-state Lagrangian)."""
    bld = pb.build(th); G = bld[0]; N = pb.N; n = G["n"]; ne = len(pb.T); h = pb.h; xs, Bs, Wms = r["xs"], r["Bs"], r["Wms"]; X = lambda k: xs[k + 1]
    F = frame_forces(pb, r["Fs"]); xf = {f: X(pb.ns + f * pb.sub) for f in obs["surf"]}; L, rF, rs = loss_parts(pb, obs, F, xf, th)
    # dL/dF_frame (time offset: derivative taken at toff = 0 only)
    assert th.get("toff", 0.0) == 0.0
    cF = 2.0 * obs["wF"] * rF; gx = {}                                                                 # direct dL/dx_k from the surface term
    for f, (idx, p, nrm) in obs["surf"].items():
        g = np.zeros((n, 3)); g[idx] = 2.0 * obs["wS"] * rs[f][:, None] * nrm; gx[pb.ns + f * pb.sub] = g
    lam = {N + 1: np.zeros((n, 3)), N + 2: np.zeros((n, 3))}; beta = np.zeros((ne, 3, 3)); om = np.zeros(ne); o_next = None
    ev = lambda k: step_eval(pb, th, bld, k, X(k), X(k - 1), X(k - 2), Bs[k - 1], Wms[k - 1], want_K=True)
    m3 = G["m"][:, None]; store = {}
    for k in range(N, 0, -1):
        o = ev(k); E = o["E"]; ck = cF[pb.frame_of(k)] / pb.sub if k > pb.ns else np.zeros(3)
        rhs = gx.get(k, np.zeros((n, 3))) + np.einsum("nij,i->nj", o["Ks"], ck)                        # dL/dFs_k dFs_k/dx_k; Fs = -(sum f), d(-f)/dx = Ks
        if o_next is not None:                                                                         # quantities of step k+1
            En = o_next["E"]; l1 = lam[k + 1]; Lm = lam_mat(G, l1)
            beta_k = En["dec"] * beta - G["vol"][:, None, None] * En["g"] * np.swapaxes(En["F"], 1, 2) @ Lm
            GS, sWm = S_vjp(En, beta); gam = En["cf"] * (En["dec"] - 1.0)
            _, _, sw = hist_update(En)
            om_k = -G["vol"] * En["al"] * En["dkap_m"] * np.einsum("eij,eij->e", En["P0"], Lm) + gam * sWm + np.where(sw, 0.0, 1.0) * om
            ck1 = cF[pb.frame_of(k + 1)] / pb.sub if k + 1 > pb.ns else np.zeros(3)
            rhs = rhs + m3 * (-2.0 / h ** 2 - o_next["damp"] / h) * l1 + np.einsum("nij,ni->nj", o_next["K1f"], l1) + np.einsum("nij,i->nj", o_next["K1s"], ck1)
            rhs = rhs + m3 / h ** 2 * lam[k + 2]
            cl = np.where(En["J1"] < En["jc"], G["vol"] * En["g"] * (En["cf"] - 1.0) * np.einsum("eij,eij->e", En["Pe"], Lm) / En["jc"], 0.0)
            rhs = rhs + scat(G, cl[:, None, None] * En["C1"])                                          # lagged clamp factor rJ(x_k) in step k+1
            beta, om = beta_k, om_k
        GS, _ = S_vjp(E, beta); gam = E["cf"] * (E["dec"] - 1.0); _, _, sw = hist_update(E)
        rhs = rhs - gam * scat(G, GS) - scat(G, (np.where(sw, 1.0, 0.0) * om)[:, None, None] * E["P0"])
        lam[k] = -spl.spsolve(o["K"].T.tocsc(), rhs.ravel()).reshape(n, 3); store[k] = (beta.copy(), om.copy()); o_next = o
    # initial-condition multiplier: x_0 = x_{-1} = X0(theta)
    l1 = lam[1]; ck1 = cF[pb.frame_of(1)] / pb.sub if 1 > pb.ns else np.zeros(3)
    mu0 = gx.get(0, np.zeros((n, 3))) + m3 * (-2.0 / h ** 2 - o_next["damp"] / h) * l1 + np.einsum("nij,ni->nj", o_next["K1f"], l1) + np.einsum("nij,i->nj", o_next["K1s"], ck1)
    mu0 = mu0 + m3 / h ** 2 * lam[2] if N >= 2 else mu0
    mu0 = mu0 + m3 / h ** 2 * l1
    Lm = lam_mat(G, l1); En = o_next["E"]; cl = np.where(En["J1"] < En["jc"], G["vol"] * En["g"] * (En["cf"] - 1.0) * np.einsum("eij,eij->e", En["Pe"], Lm) / En["jc"], 0.0); mu0 = mu0 + scat(G, cl[:, None, None] * En["C1"])

    def Gamma(tq):
        """Frozen-state Lagrangian as a function of the parameters."""
        b2 = pb.build(tq); tot = (mu0 * b2[3]).sum(); Fs = np.zeros((N + 1, 3))
        for k in range(1, N + 1):
            o = step_eval(pb, tq, b2, k, X(k), X(k - 1), X(k - 2), Bs[k - 1], Wms[k - 1]); E = o["E"]; Bn, Wn, _ = hist_update(E); bk, ok = store[k]
            tot += (lam[k] * o["R"]).sum() - (bk * Bn).sum() - (ok * Wn).sum(); Fs[k] = o["Fs"]
        return tot + loss_parts(pb, obs, frame_forces(pb, Fs), xf, tq)[0]

    grad = {}
    for key, st in (dth or {}).items():
        if key == "toff":
            Fp = np.concatenate([F[1:], F[-1:]]); Fm = np.concatenate([F[:1], F[:-1]]); grad[key] = float((cF * (Fp - Fm) / 2.0).sum() * pb.fps); continue
        tp = dict(th); tm = dict(th); tp[key] += st; tm[key] -= st; grad[key] = (Gamma(tp) - Gamma(tm)) / (2 * st)
    return grad, L, lam


# ------------------------------------------------------------------------------------------------------------------ test mesh
def cube_mesh(nx, L):
    g = np.linspace(-L / 2, L / 2, nx + 1); V = np.array([[x, y, z] for x in g for y in g for z in g]); idx = lambda i, j, k: (i * (nx + 1) + j) * (nx + 1) + k; T = []
    for i in range(nx):
        for j in range(nx):
            for k in range(nx):
                c = [idx(i + a, j + b, k + cc) for a in (0, 1) for b in (0, 1) for cc in (0, 1)]       # c[4a + 2b + c]
                for p in ((1, 3), (1, 5), (2, 3), (2, 6), (4, 5), (4, 6)):
                    T.append([c[0], c[p[0]], c[p[1]], c[7]])
    T = np.array(T); Dm = np.transpose(V[T[:, 1:]] - V[T[:, :1]], (0, 2, 1)); neg = np.linalg.det(Dm) < 0; T[neg] = T[neg][:, [0, 2, 1, 3]]
    return V, T, boundary(T)
