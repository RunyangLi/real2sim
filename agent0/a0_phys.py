"""agent0 physics tools (CPU side; forwards go through a0_common.run_forwards): residual vector, sensitivities, identifiability, staged Gauss-Newton with
Broyden updates, attribution, propagation of the geometric uncertainty. Residuals are in units of the noise (force sigma_F, surface points sigma_s)."""
import numpy as np
from a0_common import *
import a0_geom as G

CAND = ("hmu", "ha", "hh", "hs", "g1"); NAMES = dict(hmu="sigma_p", ha="eps_p", hh="H", hs="s", g1="g1")
BOUNDS = dict(ha=(0.01, 0.2), hh=(0.2, 0.95), hs=(1.0, 10.0), g1=(0.05, 0.8)); REL = 0.05
ALIGN = ("rod", "time", "table"); ASTEP = dict(rod=0.001, time=0.005, table=0.0005)                  # m, s, m


class TakeObs:
    """Observation of one take prepared for the physics residual: force per frame; points near the stick end in the deformed frames."""

    def __init__(self, tk, tri_local, sig_F, sig_s, near=0.060):
        self.tk = tk; self.sig_F = sig_F; self.sig_s = sig_s; self.tl = tri_local; self.frames = [k for k in range(1, tk["nf"]) if not tk["free"][k]]
        self.pts = [tk["pts"][k][np.linalg.norm(tk["pts"][k] - tk["tips"][k], axis=1) < near] for k in self.frames]; self.nF = tk["nf"] - 1; self.nS = int(sum(len(p) for p in self.pts)); self.surf = None

    def residual(self, Z, tshift=0.0):
        F = Z["F"][:, 2].astype(float); t = np.arange(len(F)) / 30.0
        if tshift:
            F = np.interp(t + tshift, t, F)
        rF = (F[1:] - self.tk["F"][1:, 2]) / self.sig_F; rs = []
        for k, P in zip(self.frames, self.pts):
            X = Z["Xs"][k].astype(float); self.surf = G.Surf(X, self.tl) if self.surf is None else self.surf.update(X); rs.append(self.surf.closest(P)[0] / self.sig_s)
        return np.r_[rF, np.concatenate(rs) if rs else np.zeros(0)]


class Phys:
    """Physics problem of one scenario at a fixed geometry. shape nodes V, start poses {take: (R, t)}, material dict (all law parameters), alignment dict."""

    def __init__(self, scene, V, poses, mat, counter, tag, takes=None):
        self.sc = scene; self.V = np.asarray(V, float); self.poses = poses; self.mat = dict(mat); self.mat0 = dict(mat); self.cnt = counter; self.tag = tag; pub = scene["pub"]
        self.takes = list(pub["takes_fit"]) if takes is None else takes; surf = np.unique(scene["tri"]); loc = -np.ones(scene["tri"].max() + 1, int); loc[surf] = np.arange(len(surf)); self.tl = loc[scene["tri"]]
        self.obs = {n: TakeObs(scene["takes"][n], self.tl, pub["sigma_F"], pub["sigma_s"]) for n in set(self.takes) | {pub["take_holdout"]}}
        self.align = dict(rod=0.0, time=0.0, table=0.0); self.zf = pub["z_floor"]; self.J = {}; self.r = None; self.free = []; self.afree = []; self.log = []

    # ---- forwards
    def jobs(self, mat=None, V=None, align=None, takes=None):
        mat = self.mat if mat is None else mat; V = self.V if V is None else V; al = self.align if align is None else align
        return [make_job(n, V, mat, self.poses[n][0], self.poses[n][1], self.sc["takes"][n]["traj"], zf=self.zf + al["table"], rod_shift=al["rod"]) for n in (self.takes if takes is None else takes)]

    def resid(self, Zs, align=None, takes=None):
        al = self.align if align is None else align; return np.concatenate([self.obs[n].residual(Z, al["time"]) for n, Z in zip(self.takes if takes is None else takes, Zs)])

    def evaluate(self, variants, what):
        """variants: list of dict(mat=, V=, align=) -> list of residual vectors; all forwards of the list are submitted together (parallel)."""
        jobs = []; 
        for v in variants:
            jobs += self.jobs(v.get("mat"), v.get("V"), v.get("align"))
        Z = run_forwards(jobs, f"{self.tag}:{what}", self.cnt); n = len(self.takes); return [self.resid(Z[i * n:(i + 1) * n], v.get("align")) for i, v in enumerate(variants)], [Z[i * n:(i + 1) * n] for i in range(len(variants))]

    def stats(self, r, Zs=None):
        nF = sum(self.obs[n].nF for n in self.takes); o = dict(cost=float(r @ r), n=len(r), chi2_per_n=float(r @ r / len(r)), force_rms_N=float(np.sqrt((r[self._mF()] ** 2).mean()) * self.sc["pub"]["sigma_F"]),
                                                              surf_rms_mm=float(np.sqrt((r[~self._mF()] ** 2).mean()) * self.sc["pub"]["sigma_s"] * 1e3))
        return o

    def _mF(self):
        m = []
        for n in self.takes:
            m += [True] * self.obs[n].nF + [False] * self.obs[n].nS
        return np.array(m)

    # ---- sensitivities and identifiability
    def base(self):
        (r,), (Z,) = self.evaluate([{}], "base"); self.r = r; self.Zbase = Z; return self.stats(r)

    def sensitivities(self, params=CAND):
        """Two-sided +-5 % differences; J columns per unit of log parameter."""
        if self.r is None:
            self.base()
        var = []
        for p in params:
            for sg in (1, -1):
                var.append(dict(mat=dict(self.mat, **{p: self.mat[p] * (1 + sg * REL)})))
        R, _ = self.evaluate(var, "sens")
        for i, p in enumerate(params):
            self.J[p] = (R[2 * i] - R[2 * i + 1]) / (2 * REL)
        return self.identifiability()

    def identifiability(self, params=CAND):
        ps = [p for p in params if p in self.J]; J = np.stack([self.J[p] for p in ps], 1); n = np.linalg.norm(J, axis=0); C = (J.T @ J) / np.outer(n, n)
        se1 = 1.0 / np.maximum(n, 1e-30)                                                                  # each parameter alone
        try:
            sej = np.sqrt(np.diag(np.linalg.inv(J.T @ J)))                                                 # all candidates together
        except np.linalg.LinAlgError:
            sej = np.full(len(ps), np.inf)
        tab = {p: dict(se_alone=float(se1[i]), se_joint=float(sej[i]), resp_force_N=float(np.sqrt((self.J[p][self._mF()] ** 2).mean()) * REL * self.sc["pub"]["sigma_F"]),
                       resp_surf_mm=float(np.sqrt((self.J[p][~self._mF()] ** 2).mean()) * REL * self.sc["pub"]["sigma_s"] * 1e3)) for i, p in enumerate(ps)}
        order = sorted(ps, key=lambda p: tab[p]["se_alone"]); ok = []
        for p in order:                                                                                    # smallest standard error first; a near-duplicate response is not opened
            i = ps.index(p); col = [abs(C[i, ps.index(q)]) for q in ok]; tab[p]["max_cos_with_freer"] = float(max(col)) if col else 0.0
            Jt = np.stack([self.J[q] for q in ok + [p]], 1)
            try:
                se_p = float(np.sqrt(np.diag(np.linalg.inv(Jt.T @ Jt)))[-1])
            except np.linalg.LinAlgError:
                se_p = np.inf
            tab[p]["se_with_freer"] = se_p; tab[p]["can_free"] = bool(se_p <= 0.20 and tab[p]["max_cos_with_freer"] < 0.95)
            if tab[p]["can_free"]:
                ok.append(p)
        self.ident = dict(table=tab, order=order, can_free=ok, cos={f"{a}:{b}": float(C[i, j]) for i, a in enumerate(ps) for j, b in enumerate(ps) if i < j}); return self.ident

    # ---- fit
    def _clip(self, mat):
        m = dict(mat); m["hmu"] = float(np.clip(m["hmu"], 0.3 * self.mat0["hmu"], 3.0 * self.mat0["hmu"]))
        for p, (lo, hi) in BOUNDS.items():
            m[p] = float(np.clip(m[p], lo, hi))
        return m

    def fit(self, max_forwards=40, log=print):
        """Staged Gauss-Newton with Levenberg damping and Broyden updates. Free: self.free (material, log variables) and self.afree (alignment, units of ASTEP)."""
        names = [p for p in self.ident["order"] if p in self.free] + list(self.afree); nmat = len([p for p in names if p in CAND])
        if not names:
            return dict(iters=0, note="nothing free")
        J = np.stack([self.J[p] if p in CAND else self.Ja[p] for p in names], 1); r = self.r.copy(); n0 = self.cnt.n; mu = 1e-2; hist = [float(r @ r)]; it = 0; nt = len(self.takes); stage = 1
        while self.cnt.n - n0 + nt <= max_forwards:
            k = min(stage, len(names)); Jk = J[:, :k]; H = Jk.T @ Jk; g = Jk.T @ r; d = -np.linalg.solve(H + mu * np.diag(np.diag(H)), g); dfull = np.zeros(len(names)); dfull[:k] = d
            for i, p in enumerate(names):
                dfull[i] = float(np.clip(dfull[i], -np.log(1.3), np.log(1.3))) if p in CAND else float(np.clip(dfull[i], -3.0, 3.0))
            mat = dict(self.mat); al = dict(self.align)
            for i, p in enumerate(names):
                if p in CAND:
                    mat[p] = mat[p] * np.exp(dfull[i])
                else:
                    al[p] = al[p] + dfull[i] * ASTEP[p]
            mat = self._clip(mat); (rn,), (Zn,) = self.evaluate([dict(mat=mat, align=al)], "fit"); it += 1
            eff = np.array([np.log(mat[p] / self.mat[p]) if p in CAND else (al[p] - self.align[p]) / ASTEP[p] for p in names]); c0, c1 = float(r @ r), float(rn @ rn)
            log(f"   fit iter {it}: stage {k}/{len(names)} cost {c0:.1f} -> {c1:.1f} step {np.round(eff, 4).tolist()} mu {mu:.1e}")
            if eff @ eff > 1e-12:
                J = J + np.outer(rn - r - J @ eff, eff) / (eff @ eff)                                      # Broyden update (also from rejected steps)
            if c1 < c0:
                self.mat = mat; self.align = al; r = rn; self.Zbase = Zn; mu = max(mu / 3.0, 1e-4); hist.append(c1)
                small = (c0 - c1) / c0 < 0.01 or np.abs(eff).max() < 0.01
                if small and stage >= len(names):
                    break
                stage += 1
            else:
                mu *= 4.0
                if mu > 1e3:
                    break
        for i, p in enumerate(names):
            if p in CAND:
                self.J[p] = J[:, i]
            else:
                self.Ja[p] = J[:, i]
        self.r = r; Jf = J; cov = np.linalg.inv(Jf.T @ Jf); se = np.sqrt(np.diag(cov)); self.fitinfo = dict(names=names, se={p: float(se[i]) for i, p in enumerate(names)}, cov=cov, hist=hist, iters=it, forwards=self.cnt.n - n0)
        return dict(self.stats(r), iters=it, forwards=self.cnt.n - n0, cost_hist=hist, se=self.fitinfo["se"], mat={p: float(self.mat[p]) for p in CAND}, align=dict(self.align))

    def holdout(self):
        """Force rms on the held-out take (pokes as observed), with the current model."""
        n = self.sc["pub"]["take_holdout"]; Z = run_forwards(self.jobs(takes=[n]), f"{self.tag}:holdout", None); r = self.obs[n].residual(Z[0], self.align["time"]); nF = self.obs[n].nF
        return dict(force_rms_N=float(np.sqrt((r[:nF] ** 2).mean()) * self.sc["pub"]["sigma_F"]), surf_rms_mm=float(np.sqrt((r[nF:] ** 2).mean()) * self.sc["pub"]["sigma_s"] * 1e3), wall=float(Z[0]["wall"]))

    # ---- geometry directions, alignment, attribution, propagation
    def geometry_jac(self, modes):
        """modes: (k, nodes, 3) displacement fields of one standard deviation each. Two-sided differences at +-2 std; columns per std."""
        var = []
        for m in modes:
            for sg in (2.0, -2.0):
                var.append(dict(V=self.V + sg * m))
        R, _ = self.evaluate(var, "Jg"); self.Jg = np.stack([(R[2 * i] - R[2 * i + 1]) / 4.0 for i in range(len(modes))], 1); return self.Jg

    def alignment_jac(self):
        var = []
        for a in ("rod", "table"):
            for sg in (1, -1):
                var.append(dict(align=dict(self.align, **{a: self.align[a] + sg * ASTEP[a]})))
        R, _ = self.evaluate(var, "Ja"); self.Ja = dict(rod=(R[0] - R[1]) / 2.0, table=(R[2] - R[3]) / 2.0)
        rp = self.resid(self.Zbase, dict(self.align, time=self.align["time"] + ASTEP["time"])); rm = self.resid(self.Zbase, dict(self.align, time=self.align["time"] - ASTEP["time"])); self.Ja["time"] = (rp - rm) / 2.0
        return self.Ja

    def attribution(self):
        r = self.r; Jm = np.stack([self.J[p] for p in CAND if p in self.J], 1); Qm, _ = np.linalg.qr(Jm); pm = Qm @ (Qm.T @ r); rr = r - pm; tot = float(r @ r); out = dict(share_material=float(pm @ pm) / tot)
        def perp(J):
            return J - Qm @ (Qm.T @ J)
        if getattr(self, "Jg", None) is not None:
            Jp = perp(self.Jg); Qg, _ = np.linalg.qr(Jp); pg = Qg @ (Qg.T @ rr); coef = np.linalg.lstsq(Jp, rr, rcond=None)[0]
            out.update(share_geometry=float(pg @ pg) / tot, z=[float(abs(c)) for c in coef], implied_std=[float(-c) for c in coef])
        else:
            out.update(share_geometry=0.0, z=[], implied_std=[])
        out["share_neither"] = 1.0 - out["share_material"] - out["share_geometry"]; al = {}
        for a in ALIGN:
            j = perp(self.Ja[a]); c = float(j @ rr / max(j @ j, 1e-30)); al[a] = dict(share=float(c * c * (j @ j)) / tot, implied=float(-c * ASTEP[a]))
        out["alignment"] = al; out["cost"] = tot; out["chi2_per_n"] = tot / len(r); self.attr = out; return out

    def propagate(self):
        """R5: interval of every free material parameter = 2 sqrt(data variance + sum over geometric directions of (dm_k)^2); dm = -(Jm^T Jm)^-1 Jm^T Jg (per std)."""
        names = [p for p in self.fitinfo["names"]] if getattr(self, "fitinfo", None) else []; out = {}
        if not names:
            return out
        Jf = np.stack([self.J[p] if p in CAND else self.Ja[p] for p in names], 1); cov = np.linalg.inv(Jf.T @ Jf); dm = -cov @ Jf.T @ self.Jg if getattr(self, "Jg", None) is not None else np.zeros((len(names), 0))
        for i, p in enumerate(names):
            sd = float(np.sqrt(cov[i, i])); sg = float(np.sqrt((dm[i] ** 2).sum())); tot = float(np.hypot(sd, sg))
            if p in CAND:
                out[p] = dict(est=float(self.mat[p]), se_data_rel=sd, se_geom_rel=sg, lo=float(self.mat[p] * np.exp(-2 * tot)), hi=float(self.mat[p] * np.exp(2 * tot)), dm_per_dir=dm[i].tolist())
            else:
                out[p] = dict(est=float(self.align[p]), se_data=sd * ASTEP[p], se_geom=sg * ASTEP[p], lo=float(self.align[p] - 2 * tot * ASTEP[p]), hi=float(self.align[p] + 2 * tot * ASTEP[p]))
        return out
