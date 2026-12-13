"""Joint identification of geometry scale and material on one PokeFlex take, CMA-ES over an MPM simulation.

    variables  x = (g, nu, mu, tau): geometry scale, Poisson's ratio, stick friction, damping time [s]
    inside     E = E0 * s, s = least-squares scale between simulated and measured force (closed form)
    objective  J(x) = (rms_F / sigma_F)^2 + (rms_s / sigma_s)^2
                 rms_F: rms over all frames of the fit pokes (loading and unloading) of |s F_sim - F_meas|, 3 components
                 rms_s: rms distance from the per-frame dataset mesh points to the simulated surface (near the stick left out)
    simulation Newton implicit MPM, Hencky hyperelastic; particles of the start model sampled once, g scales positions and volumes
"""
import argparse, json, os, time, multiprocessing as mp
import numpy as np
from scipy.spatial import cKDTree

NAMES = ("g", "nu", "mu", "tau")
LO = np.array([0.90, 0.00, 0.0, 0.00]); HI = np.array([1.50, 0.45, 1.0, 0.15])
_P = None


class CMAES:
    """Plain (mu/mu_w, lambda)-CMA-ES (Hansen's tutorial equations)."""

    def __init__(self, x0, sigma, lam=None, seed=0):
        n = self.n = len(x0); self.m = np.array(x0, float); self.sigma = float(sigma)
        self.lam = lam or 4 + int(3 * np.log(n)); self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1)); self.w = w / w.sum(); self.mueff = 1.0 / (self.w**2).sum()
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n); self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff); self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0.0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.pc = np.zeros(n); self.ps = np.zeros(n); self.C = np.eye(n); self.chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.rng = np.random.default_rng(seed); self.gen = 0

    def ask(self):
        d2, self.B = np.linalg.eigh(self.C); self.D = np.sqrt(np.maximum(d2, 1e-20))
        self.y = (self.rng.standard_normal((self.lam, self.n)) * self.D) @ self.B.T
        return self.m + self.sigma * self.y

    def tell(self, f):
        idx = np.argsort(f)[: self.mu]; yw = self.w @ self.y[idx]; self.gen += 1
        self.m = self.m + self.sigma * yw
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * (self.B @ ((self.B.T @ yw) / self.D))
        hsig = np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / self.chiN < 1.4 + 2 / (self.n + 1)
        self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        ys = self.y[idx]
        self.C = (1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C) + self.cmu * (ys.T * self.w) @ ys
        self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1))


class Problem:
    def __init__(self, a):
        import warp as wp
        import mpm_sim
        from poke_real import load_take, place_model, footprint
        from poke_obj import split_by_force
        self.a = a; self.M = mpm_sim
        self.dev = a.device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        self.tk = load_take(a.take)
        hull0 = place_model(a.model_glb, self.tk["hull"]) if a.model_glb else self.tk["hull"]
        self.h0 = float(hull0[:, 2].max()); self.c0 = np.r_[footprint(hull0)[1], 0.0]
        th = footprint(hull0)[0]; c, s = np.cos(th), np.sin(th); R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])   # lattice along the body's sides
        Pl, self.sp0, self.surf, self.bottom, offl = mpm_sim.sample_hull((hull0 - self.c0) @ R, a.voxel / a.ppc)
        self.P0 = Pl @ R.T + self.c0; self.off0 = offl @ R.T
        self.runs = split_by_force(self.tk["F"][:, 2]); self.pts = np.load(a.frames)["pts"]
        self.fit = [int(s) for s in a.fit.split(",")]; self.val = [int(s) for s in a.val.split(",")]

    def poke(self, x, p):
        g, nu, mu, tau = [float(v) for v in x]; a = self.a; i0, i1 = self.runs[p - 1]
        low = np.flatnonzero(self.tk["tip"][i0 : i1 + 1, 2] < a.zmin)
        if len(low):
            i1 = i0 + int(low[0]) - 1                                       # keep the loading part down to the tip height zmin
        tip = self.tk["tip"][i0 : i1 + 1]
        Fm = self.tk["F"][i0 : i1 + 1] - self.tk["F"][max(i0 - 3, 0) : i0 + 2].mean(0)
        r = self.M.simulate_poke_mpm((self.P0 - self.c0) * g + self.c0, self.sp0 * g, self.surf, self.bottom, a.E0, nu, tip, a.radius, mass=a.mass,
                                     voxel=a.voxel, friction=mu, damping=tau, substeps=a.substeps, iters=a.iters, tol=a.tol, device=self.dev,
                                     solver=tuple(a.solver.split(",")) if "," in a.solver else a.solver, surf_offset=self.off0 * g, sign=a.sign, mass_scale=a.mass_scale)
        d2 = []
        for j in range(len(tip)):
            Pd = self.pts[i0 + j]; m = (np.hypot(Pd[:, 0] - tip[j, 0], Pd[:, 1] - tip[j, 1]) > a.exclude) & (Pd[:, 2] > 0.008)
            d2.append(cKDTree(r["surface"][j]).query(Pd[m])[0] ** 2)
        return dict(Fm=Fm, Fs=r["force"], d2=np.concatenate(d2), tipz=tip[:, 2])

    def evaluate(self, x, pokes, full=False, E=None):
        t0 = time.time(); per = {p: self.poke(x, p) for p in pokes}
        num = sum(float((per[p]["Fs"] * per[p]["Fm"]).sum()) for p in pokes); den = sum(float((per[p]["Fs"] ** 2).sum()) for p in pokes)
        s = max(num / den, 0.0) if (E is None and den > 0) else (0.0 if E is None else E / self.a.E0)
        rF = float(np.sqrt(np.mean(np.concatenate([np.sum((s * per[p]["Fs"] - per[p]["Fm"]) ** 2, 1) for p in pokes]))))
        rS = float(np.sqrt(np.mean(np.concatenate([per[p]["d2"] for p in pokes]))))
        out = dict(J=(rF / self.a.sigma_F) ** 2 + (rS / self.a.sigma_s) ** 2, E=s * self.a.E0, rF=rF, rS=rS, sec=time.time() - t0)
        if full:
            out["per"] = per
        return out


def _init(a):
    global _P
    _P = Problem(a)


def _eval(x):
    try:
        r = _P.evaluate(x, _P.fit)
        if np.isfinite(r["J"]):
            return r
    except Exception as e:
        print("evaluation failed:", np.round(x, 4).tolist(), type(e).__name__, str(e)[:200], flush=True)
    return dict(J=1e6, E=float("nan"), rF=float("nan"), rS=float("nan"), sec=0.0)


def to_x(u):
    return LO + np.clip(u, 0.0, 1.0) * (HI - LO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("take"); ap.add_argument("--frames", required=True); ap.add_argument("--model_glb", default=None)
    ap.add_argument("--voxel", type=float, default=0.005); ap.add_argument("--ppc", type=int, default=2); ap.add_argument("--E0", type=float, default=37000.0)
    ap.add_argument("--mass", type=float, default=0.140); ap.add_argument("--radius", type=float, default=0.010)
    ap.add_argument("--substeps", type=int, default=4); ap.add_argument("--iters", type=int, default=100); ap.add_argument("--sign", type=float, default=1.0)
    ap.add_argument("--fit", default="1,2"); ap.add_argument("--val", default="3,4")
    ap.add_argument("--sigma_F", type=float, default=3.0); ap.add_argument("--sigma_s", type=float, default=0.002); ap.add_argument("--exclude", type=float, default=0.030)
    ap.add_argument("--x0", default="1.0,0.2,0.5,0.03"); ap.add_argument("--sigma0", type=float, default=0.25)
    ap.add_argument("--lam", type=int, default=8); ap.add_argument("--gens", type=int, default=12); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--compare", default="1.265,0.1,0.5,0.0"); ap.add_argument("--device", default=None); ap.add_argument("--out", default=None)
    ap.add_argument("--solver", default="gs"); ap.add_argument("--tol", type=float, default=1e-6); ap.add_argument("--mass_scale", type=float, default=10.0)
    ap.add_argument("--zmin", type=float, default=0.0, help="use each poke only until the stick tip first goes below this height [m]")
    ap.add_argument("--probe", default=None, help="only evaluate this x (g,nu,mu,tau) on --probe_pokes and print force per frame")
    ap.add_argument("--probe_pokes", default="2")
    a = ap.parse_args()
    pr = Problem(a)
    if a.probe:
        x = np.array([float(v) for v in a.probe.split(",")]); pk = [int(v) for v in a.probe_pokes.split(",")]
        r = pr.evaluate(x, pk, full=True)
        for p in pk:
            per = r["per"][p]; k = int(np.argmin(per["tipz"]))
            print(f"probe poke {p}: {len(pr.P0)} particles, voxel {1e3*a.voxel:.1f} mm, solver {a.solver}, substeps {a.substeps}, iters {a.iters}, mass x{a.mass_scale:g}, E0 {a.E0/1e3:.1f} kPa | raw sim Fz at E0: peak {per['Fs'][:,2].max():.2f} N, at deepest frame {per['Fs'][k,2]:.2f} N; measured peak {per['Fm'][:,2].max():.2f} N")
            print("   sim Fz/E0-raw:", np.round(per["Fs"][:, 2], 1).tolist()); print("   measured Fz  :", np.round(per["Fm"][:, 2], 1).tolist())
            print("   sim Fx,Fy at deepest:", np.round(per["Fs"][k, :2], 2).tolist(), "measured:", np.round(per["Fm"][k, :2], 2).tolist())
        print(f"probe: scale -> E {r['E']/1e3:.1f} kPa, force rms {r['rF']:.2f} N, shape rms {1e3*r['rS']:.2f} mm, J {r['J']:.2f} | {r['sec']:.0f} s")
        return
    print(f"MPM, device {pr.dev}, voxel {1e3*a.voxel:.1f} mm, {len(pr.P0)} particles sampled once from the start model (height {1e3*pr.h0:.1f} mm); g scales positions and volumes")
    print(f"pokes (frames) {[(i0+1, i1+1) for i0, i1 in pr.runs]}; fit on {pr.fit}, validate on {pr.val}; sigma_F {a.sigma_F} N, sigma_s {1e3*a.sigma_s} mm"
          + (f"; each poke used until the tip is below {1e3*a.zmin:.0f} mm" if a.zmin > 0 else "; whole pokes (loading and unloading)"))
    print(f"numerics: substeps {a.substeps}, iterations {a.iters}, mass x{a.mass_scale:g}, E0 {a.E0/1e3:.1f} kPa, solver {a.solver}")
    print("bounds: " + ", ".join(f"{n} [{lo}, {hi}]" for n, lo, hi in zip(NAMES, LO, HI)) + f"; CMA-ES lambda {a.lam}, generations {a.gens}, workers {a.workers}")
    u0 = (np.array([float(v) for v in a.x0.split(",")]) - LO) / (HI - LO)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    es = CMAES(u0, a.sigma0, lam=a.lam); best = None; hist = []; allX = []; allJ = []; allE = []
    pool = mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a,)) if a.workers > 1 else None
    t_all = time.time()
    for gen in range(a.gens):
        U = es.ask(); X = [to_x(u) for u in U]; t0 = time.time()
        R = pool.map(_eval, X) if pool else [pr.evaluate(x, pr.fit) for x in X]
        allX += X; allJ += [r["J"] for r in R]; allE += [r["E"] for r in R]
        f = np.array([r["J"] + 50.0 * float(((u - np.clip(u, 0, 1)) ** 2).sum()) for r, u in zip(R, U)])
        es.tell(f)
        i = int(np.argmin(f)); hist.append([gen, f.min(), float(np.median(f)), es.sigma, *to_x(es.m)])
        if best is None or f[i] < best[0]:
            best = (float(f[i]), X[i].copy(), R[i])
        print(f"gen {gen+1:2d}: best J {f.min():7.2f} (g {X[i][0]:.3f} nu {X[i][1]:.3f} mu {X[i][2]:.2f} tau {X[i][3]:.3f} -> E {R[i]['E']/1e3:.1f} kPa, force rms {R[i]['rF']:.2f} N, shape rms {1e3*R[i]['rS']:.2f} mm) | "
              f"median J {np.median(f):7.2f} | mean now g {to_x(es.m)[0]:.3f} nu {to_x(es.m)[1]:.3f} mu {to_x(es.m)[2]:.2f} tau {to_x(es.m)[3]:.3f} | step {es.sigma:.3f} | {time.time()-t0:.0f} s", flush=True)
        if a.out:
            np.savez_compressed(a.out + "_hist.npz", hist=np.array(hist), X=np.array(allX), J=np.array(allJ), E=np.array(allE))
    if pool:
        pool.close()
    xm = to_x(es.m); rm = pr.evaluate(xm, pr.fit)
    xb = xm if rm["J"] <= best[0] else best[1]
    print(f"search done: {a.gens * a.lam} evaluations in {(time.time()-t_all)/60:.1f} min; J at the final mean {rm['J']:.2f}, best sampled {best[0]:.2f}")
    out = dict(hist=np.array(hist), names=json.dumps(NAMES), X=np.array(allX), J=np.array(allJ), E=np.array(allE))
    for name, x in [("best", xb)] + ([("seq", np.array([float(v) for v in a.compare.split(",")]))] if a.compare else []):
        rf = pr.evaluate(x, pr.fit, full=True); rv = pr.evaluate(x, pr.val, full=True, E=rf["E"])
        print(f"{name}: g {x[0]:.3f} (height {1e3*pr.h0*x[0]:.1f} mm), E {rf['E']/1e3:.1f} kPa, nu {x[1]:.3f}, mu {x[2]:.2f}, tau {x[3]:.3f} s | fit: J {rf['J']:.2f}, force rms {rf['rF']:.2f} N, shape rms {1e3*rf['rS']:.2f} mm | "
              f"validation: force rms {rv['rF']:.2f} N, shape rms {1e3*rv['rS']:.2f} mm")
        out[f"{name}_x"] = x; out[f"{name}_E"] = rf["E"]
        for p in pr.fit + pr.val:
            per = (rf if p in pr.fit else rv)["per"][p]; Fp = rf["E"] / a.E0 * per["Fs"]; k = int(np.argmin(per["tipz"]))
            print(f"   poke {p} ({'fit' if p in pr.fit else 'val'}): force rms {np.sqrt(np.mean(np.sum((Fp-per['Fm'])**2,1))):5.2f} N | peak predicted {Fp[:,2].max():5.1f} N, measured {per['Fm'][:,2].max():5.1f} N ({100*(Fp[:,2].max()/per['Fm'][:,2].max()-1):+.0f} %) | shape rms {1e3*np.sqrt(per['d2'].mean()):.2f} mm")
            out[f"{name}_p{p}_Fm"] = per["Fm"]; out[f"{name}_p{p}_Fp"] = Fp; out[f"{name}_p{p}_tipz"] = per["tipz"]; out[f"{name}_p{p}_d2"] = per["d2"].astype(np.float32)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); np.savez_compressed(a.out + ".npz", **out); print("saved", a.out + ".npz")


if __name__ == "__main__":
    main()
