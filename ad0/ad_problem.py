"""ad0 problem: configuration, synthetic scenes (A: wrong geometry and material, C: right geometry, wrong material), the joint objective
L = L_F (rod force) + L_pc (point-to-plane, frozen correspondences) + L_reg (surface Laplacian on a) with its gradient by the
checkpointed adjoint, the whitening by the point-cloud Gauss-Newton matrix, and the L-BFGS loop with correspondence updates."""
import json, time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve, solve_triangular
import ad_geom as G
import ad_sim as S

FIT_POKES = (0, 1, 2); HOLD_POKE = 3


def make_mesh(n=8, L=0.1):
    X0, T = G.cube_mesh(n, L); tri, surf = G.surface(X0, T); bot = np.where(np.abs(X0[:, 2]) < 1e-12)[0]
    ilow = int(bot[np.argmin(np.linalg.norm(X0[bot, :2] - 0.5 * L, axis=1))]); return dict(X0=X0, T=T, tri=tri, surf=surf, ilow=ilow, L=L, n=n)


def make_cfg(mesh, E=5.0e4, nu=0.1, rho=37.0, eta=30.0, rad=0.020):
    L = mesh["L"]; X0, T = mesh["X0"], mesh["T"]; M = rho * L ** 3; mu = E / (2 * (1 + nu))
    Xt = X0[T]; vol = np.abs(np.linalg.det(np.transpose(Xt[:, 1:] - Xt[:, :1], (0, 2, 1)))) / 6.0
    fa = [0.5 * np.linalg.norm(np.cross(Xt[:, b] - Xt[:, a], Xt[:, c] - Xt[:, a]), axis=1) for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))]
    alt = 3.0 * vol / np.max(fa, axis=0)
    mu_hi, nu_hi = 1.8 * mu, 0.35; cp = np.sqrt((2 * mu_hi * nu_hi / (1 - 2 * nu_hi) + 2 * mu_hi) / rho); dt_m = 0.3 * alt.min() / cp       # bounds of the search
    dt_v = 0.25 * rho * alt.min() ** 2 / eta                                                       # Kelvin-Voigt (explicit diffusion limit)
    m = np.zeros(len(X0)); np.add.at(m, T.ravel(), np.repeat(rho * vol / 4, 4)); A = np.zeros(len(X0)); tri = mesh["tri"]
    np.add.at(A, tri.ravel(), np.repeat(G.tri_area(X0, tri) / 3, 3)); kA = 2.0e7; dt_c = 0.6 / np.sqrt(kA * (A / m).max())          # corner nodes of single tets limit the contact step
    fps = 100.0; dt = min(dt_m, dt_c, dt_v); sub = int(np.ceil(1.0 / fps / dt)); dt = 1.0 / fps / sub
    return dict(M=M, zf=0.0, gap=2.0e-4, g=9.81, kA=kA, mu_f=0.5, rad=rad, len=0.19, mu_s=0.5, mu_sd=0.0, fps=fps, dt=dt, sub=sub, settle=0.06, settle_damp=60.0,
                poke_damp=0.0, eta=float(eta), chunk=100, E=E, nu=nu, mu=mu, rho=rho)


def make_pokes(mesh, cfg, nf=15, depth=0.009, above=0.003):
    """Vertical pokes on the top face (rod axis up), raised-cosine travel: from `above` over the nominal top to `depth` below it and back."""
    L = mesh["L"]; top = L + cfg["gap"]; cen = [(0.50, 0.50), (0.28, 0.30), (0.72, 0.32), (0.38, 0.72)]; out = []
    for cx, cy in cen:
        t = np.arange(nf + 1) / nf; s = 0.5 * (1 - np.cos(2 * np.pi * t)); z = top + above - (above + depth) * s
        tips = np.stack([np.full(nf + 1, cx * L), np.full(nf + 1, cy * L), z], 1); axes = np.tile([0.0, 0.0, 1.0], (nf + 1, 1)); out.append(dict(tips=tips, axes=axes, c=(cx * L, cy * L)))
    return out


def true_a(mesh, par, sig=0.018):
    """Truth geometry (normal displacements on the surface nodes): two bumps under pokes 1 and 2, one on the top away from the pokes, one on a side face."""
    L = mesh["L"]; Xs = par.X0[par.surf]; a = np.zeros(par.ns); top = np.abs(Xs[:, 2] - L) < 1e-9; side = np.abs(Xs[:, 0] - L) < 1e-9
    bump = lambda c, A, msk: A * np.exp(-((Xs - np.array(c)) ** 2).sum(1) / (2 * sig ** 2)) * msk
    a += bump((0.50 * L, 0.50 * L, L), 1.5e-3, top) + bump((0.28 * L, 0.30 * L, L), -1.2e-3, top) + bump((0.75 * L, 0.80 * L, L), 1.0e-3, top) + bump((L, 0.5 * L, 0.5 * L), 1.0e-3, side)
    return a


class Problem:
    def __init__(self, mesh, cfg, pokes, obs, sig_F, sig_pc, lam, sig_a=0.002):
        self.mesh, self.cfg, self.pokes, self.obs = mesh, cfg, pokes, obs; self.sim = S.Sim(mesh, cfg); self.par = G.Param(mesh["X0"], mesh["T"], mesh["tri"])
        self.sig_F, self.sig_pc, self.lam, self.sig_a = sig_F, sig_pc, lam, sig_a; self.fit = [pokes[i] for i in FIT_POKES]; self.cor = None; self.dyn_cor = False; self.nev = 0; self.t_ev = 0.0; self.log = []

    # ---------------------------------------------------------------- correspondences (outside the tape)
    def update_cor(self, fw):
        tri = self.mesh["tri"]; self.cor = dict(free=[G.correspond(fw["xs_settle"], tri, P) for P in self.obs["pc_free"]],
                                                 cont={(p, k): G.correspond(fw["xs"][j][k], tri, P) for j, p in enumerate(FIT_POKES) for k, P in self.obs["pc_cont"][p].items()})

    def whitening(self):
        """H0 = H_pc + lam Lap^T Lap + I / sig_a^2 (point-cloud Gauss-Newton matrix in a, deformation frozen) and its Cholesky factor."""
        rows = [G.pc_gn_rows(self.par, self.mesh["tri"], c, self.sig_pc) for c in self.cor["free"] + list(self.cor["cont"].values())]
        R = sp.vstack(rows).tocsr(); H = (R.T @ R).toarray() + self.lam * (self.par.Lap.T @ self.par.Lap).toarray() + np.eye(self.par.ns) / self.sig_a ** 2
        self.H0 = H; self.Lc = np.linalg.cholesky(H)                                             # H = Lc Lc^T

    # ---------------------------------------------------------------- objective
    def evaluate(self, theta, a, grad=True):
        t0 = time.time(); X = self.par.nodes(a); Xt = X[self.mesh["T"]]
        if (np.linalg.det(np.transpose(Xt[:, 1:] - Xt[:, :1], (0, 2, 1))) <= 0).any():
            return dict(L=np.inf)
        fw = self.sim.forward(X, theta, self.fit); tri = self.mesh["tri"]; nn = len(X); out = dict(fw=fw)
        if self.dyn_cor:
            self.update_cor(fw)                                                                            # closest-point correspondences at the current state
        r = [fw["F"][j][1:] - self.obs["F"][p][1:] for j, p in enumerate(FIT_POKES)]; LF = 0.5 * sum(float((q ** 2).sum()) for q in r) / self.sig_F ** 2
        sF = [np.r_[0.0, q / self.sig_F ** 2] for q in r]; r = np.concatenate(r)
        Lpc = 0.0; s_set = np.zeros((nn, 3)); s_xs = [np.zeros((len(x), nn, 3)) for x in fw["xs"]]
        for P, c in zip(self.obs["pc_free"], self.cor["free"]):
            e = G.pc_residual(fw["xs_settle"], tri, P, c); Lpc += 0.5 * float(e @ e) / self.sig_pc ** 2; s_set += G.pc_seed(nn, tri, c, e, self.sig_pc)
        for (p, k), c in self.cor["cont"].items():
            j = FIT_POKES.index(p); e = G.pc_residual(fw["xs"][j][k], tri, self.obs["pc_cont"][p][k], c); Lpc += 0.5 * float(e @ e) / self.sig_pc ** 2
            s_xs[j][k] += G.pc_seed(nn, tri, c, e, self.sig_pc)
        La = self.par.Lap @ a; Lreg = 0.5 * self.lam * float(La @ La) + 0.5 * float(a @ a) / self.sig_a ** 2      # smoothness + weak prior (unobserved regions, e.g. the bottom)
        out.update(L=LF + Lpc + Lreg, LF=LF, Lpc=Lpc, Lreg=Lreg, frms=float(np.sqrt((r ** 2).mean())))
        if grad:
            b = self.sim.backward(fw, self.fit, sF, s_xs, s_set); out["gtheta"] = b["gtheta"]; out["ga"] = self.par.grad_a(b["gX"]) + self.lam * (self.par.Lap.T @ La) + a / self.sig_a ** 2; out["gX"] = b["gX"]
        self.nev += 1; self.t_ev += time.time() - t0; return out

    # ---------------------------------------------------------------- optimisation in whitened variables
    def pack(self, theta, a):
        return np.r_[theta[0] / 0.2, theta[1] / 0.1, self.Lc.T @ a]

    def unpack(self, y):
        return np.array([y[0] * 0.2, y[1] * 0.1]), solve_triangular(self.Lc.T, y[2:], lower=False)

    def solve(self, theta0, a0, rounds=5, iters=12, say=print):
        theta, a = np.array(theta0, float), np.array(a0, float); fw = self.sim.forward(self.par.nodes(a), theta, self.fit); self.update_cor(fw); self.whitening()
        for rd in range(rounds):
            if rd > 0:
                fw = self.sim.forward(self.par.nodes(a), theta, self.fit); self.update_cor(fw)     # correspondences renewed; whitening kept
            hist = []

            def fun(y):
                th, aa = self.unpack(y); o = self.evaluate(th, aa)
                if not np.isfinite(o["L"]):
                    return 1e30, np.zeros_like(y)
                g = np.r_[o["gtheta"][0] * 0.2, o["gtheta"][1] * 0.1, solve_triangular(self.Lc, o["ga"], lower=True)]
                hist.append(dict(L=o["L"], LF=o["LF"], Lpc=o["Lpc"], Lreg=o["Lreg"], frms=o["frms"], theta=th.tolist(), y=np.array(y)))
                say(f"      eval {len(hist)}: log mu {th[0]:.4f}, nu {th[1]:.4f}; L {o['L']:.1f} (force {o['LF']:.1f}, points {o['Lpc']:.1f}, reg {o['Lreg']:.1f}), force rms {o['frms']:.3f} N"); return o["L"], g
            y0 = self.pack(theta, a); L0 = fun(y0)[0]
            res = minimize(fun, y0, jac=True, method="L-BFGS-B", bounds=[(None, None), (0.0, 3.5)] + [(None, None)] * self.par.ns, options=dict(maxiter=iters, maxfun=iters + 8))
            yb = min(hist, key=lambda q: q["L"]); theta, a = self.unpack(yb["y"]); res.fun = min(float(res.fun), yb["L"])     # best point evaluated
            for q in hist:
                q.pop("y", None)
            best = min(hist, key=lambda q: q["L"]); self.log.append(dict(round=rd, L_start=L0, L_end=float(res.fun), evals=len(hist), msg=str(res.message), best=best))
            say(f"round {rd}: L {L0:.1f} -> {res.fun:.1f} ({len(hist)} evals), force rms {best['frms']:.4f} N, mu {np.exp(theta[0]):.0f} Pa, nu {theta[1]:.3f}, {self.t_ev / max(self.nev, 1):.1f} s per evaluation")
            if (L0 - res.fun) < 1e-4 * abs(L0):
                break
        return theta, a


def synth(mesh, cfg, pokes, a_true, theta_true, sig_F=0.122, sig_pc=0.0025, npts=1500, n_free=6, seed=0):
    """Observations from the truth: rod force of all four pokes (+ noise), point clouds of n_free frames without contact (settled shape)
    and of every frame of the fitting pokes (rod neighbourhood and table band removed) (+ noise)."""
    rng = np.random.default_rng(seed); sim = S.Sim(mesh, cfg); par = G.Param(mesh["X0"], mesh["T"], mesh["tri"]); X = par.nodes(a_true)
    fw = sim.forward(X, theta_true, pokes); tri = mesh["tri"]; Fc = [f.copy() for f in fw["F"]]; F = [f + rng.normal(0, sig_F, f.shape) for f in Fc]
    pc_free = [G.sample_points(fw["xs_settle"], tri, npts, rng, cfg["zf"]) + rng.normal(0, sig_pc, (npts, 3)) for _ in range(n_free)]
    pc_cont = {p: {k: G.sample_points(fw["xs"][p][k], tri, npts, rng, cfg["zf"], tip=pokes[p]["tips"][k], ax=pokes[p]["axes"][k], keep_out=1.5 * cfg["rad"]) + rng.normal(0, sig_pc, (npts, 3))
                   for k in range(1, len(pokes[p]["tips"]))} for p in FIT_POKES}
    return dict(F=F, F_clean=Fc, pc_free=pc_free, pc_cont=pc_cont, X_true=X, fw_true=fw)


def pc_only(prob, fw, lams, folds=5, seed=0, contact=False, say=print):
    """Point-cloud-only geometry (the role of G): linearised Gauss-Newton in a with the deformation of fw frozen, lambda by K-fold cross-validation over
    point sets (frames). -> dict(lam, a, cv table). Uses prob.cor (correspondences at fw). Default: frames without contact only, as G does
    (contact frames carry the rod dent and material-dependent deformation; a geometry-only fit with them was 3x worse in a test)."""
    tri = prob.mesh["tri"]; sets = [(fw["xs_settle"], P, c) for P, c in zip(prob.obs["pc_free"], prob.cor["free"])]
    if contact:
        sets += [(fw["xs"][FIT_POKES.index(p)][k], prob.obs["pc_cont"][p][k], c) for (p, k), c in prob.cor["cont"].items()]
    Rs = [G.pc_gn_rows(prob.par, tri, c, prob.sig_pc) for _, _, c in sets]; bs = [-G.pc_residual(Xs, tri, P, c) / prob.sig_pc for Xs, P, c in sets]
    LL = (prob.par.Lap.T @ prob.par.Lap).toarray(); ns = prob.par.ns; rng = np.random.default_rng(seed); fold = rng.permutation(len(sets)) % folds; table = []
    HtH = [(R.T @ R).toarray() for R in Rs]; Htb = [R.T @ b for R, b in zip(Rs, bs)]
    for lam in lams:
        err = 0.0; npt = 0
        for f in range(folds):
            tr = [i for i in range(len(sets)) if fold[i] != f]; te = [i for i in range(len(sets)) if fold[i] == f]
            a = np.linalg.solve(sum(HtH[i] for i in tr) + lam * LL + np.eye(ns) / prob.sig_a ** 2, sum(Htb[i] for i in tr))
            for i in te:
                r = Rs[i] @ a - bs[i]; err += float(r @ r); npt += len(r)
        table.append(dict(lam=lam, cv=err / npt)); say(f"   lambda {lam:.1e}: held-out mean squared residual {err / npt:.5f} (sigma units)")
    best = min(table, key=lambda q: q["cv"]); a = np.linalg.solve(sum(HtH) + best["lam"] * LL + np.eye(ns) / prob.sig_a ** 2, sum(Htb)); return dict(lam=best["lam"], a=a, table=table)


def material_only(prob, theta0, a, iters=25, say=print):
    """Two-stage baseline: geometry fixed at a, L-BFGS on (log mu, nu) with the adjoint gradient (force + point terms)."""
    hist = []

    def fun(y):
        th = np.array([y[0] * 0.2, y[1] * 0.1]); o = prob.evaluate(th, a); hist.append(dict(L=o["L"], frms=o["frms"], theta=th.tolist()))
        say(f"      eval {len(hist)}: log mu {th[0]:.4f}, nu {th[1]:.4f}; L {o['L']:.1f} (force {o['LF']:.1f}, points {o['Lpc']:.1f}), force rms {o['frms']:.3f} N")
        return o["L"], np.array([o["gtheta"][0] * 0.2, o["gtheta"][1] * 0.1])
    res = minimize(fun, [theta0[0] / 0.2, theta0[1] / 0.1], jac=True, method="L-BFGS-B", bounds=[(None, None), (0.0, 3.5)], options=dict(maxiter=iters, maxfun=iters + 10))
    hb = min(hist, key=lambda q: q["L"]); th = np.array(hb["theta"]); res.fun = min(float(res.fun), hb["L"]); say(f"   material-only fit: {len(hist)} evaluations, L {hist[0]['L']:.1f} -> {res.fun:.1f}"); return th, hist
