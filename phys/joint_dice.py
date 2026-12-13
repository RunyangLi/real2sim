"""Joint identification on one PokeFlex take: geometry scale g, stiffness E, Poisson's ratio nu, friction mu
(and a damping time tau for the MPM backend) from one objective.

    J(g, nu, mu[, tau]) = (rms_F / sigma_F)^2 + (rms_s / sigma_s)^2
      rms_F : rms over frames of | s * F_sim - F_meas |  (3 components), s = E / E0 solved in closed form inside
      rms_s : rms distance from the per-frame dataset mesh points to the simulated surface (points near the stick left out)

Start geometry: a model file (the cube sol built), put at the dataset footprint centre and yaw; g scales it about its base centre.
Fit on some pokes, validate on the others. Search: one parameter at a time (a few values, parabola, repeat).
FEM backend: the start model is meshed once and g only scales the node coordinates (same topology for every g).
"""
import argparse, json, os, time
import numpy as np
from scipy.spatial import cKDTree
import poke_sim as PS
from poke_real import load_take, place_model, footprint, box_mesh_from_hull
from poke_obj import split_by_force


def boundary_faces(T):
    f = np.concatenate([T[:, [0, 1, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 3]], T[:, [1, 2, 3]]])
    key = np.sort(f, 1); _, idx, cnt = np.unique(key, axis=0, return_index=True, return_counts=True)
    return f[idx[cnt == 1]]


class Problem:
    def __init__(self, a):
        self.a = a
        import warp as wp
        self.dev = a.device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        self.tk = load_take(a.take)
        self.hull0 = place_model(a.model_glb, self.tk["hull"]) if a.model_glb else self.tk["hull"]
        self.c0 = np.r_[footprint(self.hull0)[1], 0.0]
        if a.backend == "fem":                                           # mesh the start model once; g only scales the node coordinates
            self.V0, self.T, _ = box_mesh_from_hull(self.hull0, a.cell)
            self.faces = boundary_faces(self.T); self.sn = np.unique(self.faces)
            self.remap = -np.ones(len(self.V0), int); self.remap[self.sn] = np.arange(len(self.sn))
            self.vol0 = PS.TetElastic(self.V0, self.T).vol.sum(); self.fixed = self.V0[:, 2] < 1e-6
        self.runs = split_by_force(self.tk["F"][:, 2])
        fr = np.load(a.frames); self.pts = fr["pts"]                     # (n_frames, M, 3) dataset mesh points, sim frame
        self.cache = {}; self.n_eval = 0

    def simulate(self, g, nu, mu, tau, poke):
        a = self.a; i0, i1 = self.runs[poke - 1]; tip = self.tk["tip"][i0 : i1 + 1]
        hull = (self.hull0 - self.c0) * g + self.c0
        if a.backend == "fem":
            V = (self.V0 - self.c0) * g + self.c0
            r = PS.simulate_poke(V, self.T, a.E0, nu, tip, a.radius, self.fixed, density=a.mass / (self.vol0 * g**3), substeps=a.substeps, iters=a.iters,
                                 settle_frames=3, friction=mu, device=self.dev, rod_shape="cylinder", keep=self.sn)
            X = r["x"]; S = np.concatenate([X, X[:, self.remap[self.faces]].mean(2)], 1)
            return r["force"], S, float(r["residual"].max())
        import mpm_sim
        r = mpm_sim.simulate_poke_mpm(hull, a.E0, nu, tip, a.radius, mass=a.mass, voxel=a.cell, friction=mu, damping=tau, substeps=a.substeps,
                                      iters=a.iters, device=self.dev)
        return r["force"], r["surface"], float("nan")

    def evaluate(self, g, nu, mu, tau, pokes, tag=""):
        key = (round(g, 4), round(nu, 4), round(mu, 4), round(tau, 5), tuple(pokes))
        if key in self.cache:
            return self.cache[key]
        a = self.a; t0 = time.time(); per = {}
        num = den = 0.0
        for p in pokes:
            i0, i1 = self.runs[p - 1]; tip = self.tk["tip"][i0 : i1 + 1]
            Fm = self.tk["F"][i0 : i1 + 1] - self.tk["F"][max(i0 - 3, 0) : i0 + 2].mean(0)
            Fs, S, res = self.simulate(g, nu, mu, tau, p)
            k = int(np.argmin(tip[:, 2])); use = np.arange(len(tip)) <= k if a.backend == "fem" or tau <= 0 else np.ones(len(tip), bool)
            # shape: dataset points of each used frame -> nearest simulated surface sample
            d2 = []
            for j in np.where(use)[0]:
                Pd = self.pts[i0 + j]; m = (np.hypot(Pd[:, 0] - tip[j, 0], Pd[:, 1] - tip[j, 1]) > a.exclude) & (Pd[:, 2] > 0.008)
                d2.append(cKDTree(S[j]).query(Pd[m])[0] ** 2)
            per[p] = dict(Fm=Fm, Fs=Fs, use=use, d2=np.concatenate(d2), res=res, tipz=tip[:, 2])
            num += float((Fs[use] * Fm[use]).sum()); den += float((Fs[use] * Fs[use]).sum())
        s = num / den if den > 0 else float("nan")
        rF = np.sqrt(np.mean(np.concatenate([np.sum((s * per[p]["Fs"][per[p]["use"]] - per[p]["Fm"][per[p]["use"]]) ** 2, 1) for p in pokes])))
        rS = np.sqrt(np.mean(np.concatenate([per[p]["d2"] for p in pokes])))
        J = (rF / a.sigma_F) ** 2 + (rS / a.sigma_s) ** 2
        out = dict(J=float(J), s=float(s), E=float(s * a.E0), rF=float(rF), rS=float(rS), per=per, g=g, nu=nu, mu=mu, tau=tau)
        self.cache[key] = out; self.n_eval += 1
        print(f"[{self.n_eval:2d}] {tag:10s} g {g:.3f} nu {nu:.3f} mu {mu:.2f} tau {tau:.3f} -> E {out['E']/1e3:6.1f} kPa | force rms {rF:5.2f} N | shape rms {1e3*rS:5.2f} mm | J {J:7.2f} | {time.time()-t0:.0f} s", flush=True)
        return out

    def line(self, x, name, values, pokes, lo, hi):
        """Evaluate J along one parameter, add the parabola minimum, return the best value seen."""
        res = {}
        for v in values:
            y = dict(x); y[name] = float(np.clip(v, lo, hi)); res[y[name]] = self.evaluate(y["g"], y["nu"], y["mu"], y["tau"], pokes, name)["J"]
        vs = np.array(sorted(res)); Js = np.array([res[v] for v in vs]); i = int(np.argmin(Js))
        if 0 < i < len(vs) - 1:
            c = np.polyfit(vs[i - 1 : i + 2], Js[i - 1 : i + 2], 2)
            if c[0] > 0:
                v = float(np.clip(-c[1] / (2 * c[0]), vs[i - 1], vs[i + 1]))
                if np.abs(vs - v).min() > 1e-3 * (hi - lo):
                    y = dict(x); y[name] = v; res[v] = self.evaluate(y["g"], y["nu"], y["mu"], y["tau"], pokes, name + "*")["J"]
        best = min(res, key=res.get); x = dict(x); x[name] = best
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("take"); ap.add_argument("--frames", required=True); ap.add_argument("--model_glb", default=None)
    ap.add_argument("--backend", default="fem"); ap.add_argument("--cell", type=float, default=0.005); ap.add_argument("--E0", type=float, default=37000.0)
    ap.add_argument("--mass", type=float, default=0.140); ap.add_argument("--radius", type=float, default=0.010)
    ap.add_argument("--substeps", type=int, default=20); ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--fit", default="1,2"); ap.add_argument("--val", default="3,4")
    ap.add_argument("--sigma_F", type=float, default=3.0); ap.add_argument("--sigma_s", type=float, default=0.002); ap.add_argument("--exclude", type=float, default=0.030)
    ap.add_argument("--g0", type=float, default=1.0); ap.add_argument("--nu0", type=float, default=0.1); ap.add_argument("--mu0", type=float, default=0.5); ap.add_argument("--tau0", type=float, default=0.0)
    ap.add_argument("--dg", type=float, default=0.12); ap.add_argument("--rounds", type=int, default=2); ap.add_argument("--compare", default="")
    ap.add_argument("--device", default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    pr = Problem(a); fit = [int(s) for s in a.fit.split(",")]; val = [int(s) for s in a.val.split(",")]
    print(f"backend {a.backend}, device {pr.dev}, cell {1e3*a.cell:.1f} mm; pokes (frames) {[(i0+1, i1+1) for i0, i1 in pr.runs]}; fit on {fit}, validate on {val}")
    if a.backend == "fem":
        print(f"one tet mesh of the start model ({len(pr.V0)} nodes, {len(pr.T)} tets); g scales its node coordinates")
    print(f"start model height {1e3*pr.hull0[:,2].max():.1f} mm; sigma_F {a.sigma_F} N, sigma_s {1e3*a.sigma_s} mm, points within {1e3*a.exclude:.0f} mm of the stick axis left out")
    x = dict(g=a.g0, nu=a.nu0, mu=a.mu0, tau=a.tau0)
    start = pr.evaluate(x["g"], x["nu"], x["mu"], x["tau"], fit, "start")
    dg, dnu = a.dg, 0.15
    for rnd in range(a.rounds):
        x = pr.line(x, "g", [x["g"] - dg, x["g"], x["g"] + dg, x["g"] + 2 * dg, x["g"] + 3 * dg] if rnd == 0 else [x["g"] - dg, x["g"], x["g"] + dg], fit, 0.8, 1.6)
        x = pr.line(x, "nu", [x["nu"] - dnu, x["nu"], x["nu"] + dnu, x["nu"] + 2 * dnu] if rnd == 0 else [x["nu"] - dnu, x["nu"], x["nu"] + dnu], fit, 0.0, 0.45)
        x = pr.line(x, "mu", [0.1, 0.3, x["mu"], 0.8] if rnd == 0 else [x["mu"] - 0.1, x["mu"], x["mu"] + 0.1], fit, 0.0, 1.2)
        if a.backend == "mpm":
            x = pr.line(x, "tau", [0.0, 0.02, 0.05, 0.1] if rnd == 0 else [0.6 * x["tau"], x["tau"], 1.5 * x["tau"]], fit, 0.0, 0.5)
        dg *= 0.25; dnu *= 0.4
    best = pr.evaluate(x["g"], x["nu"], x["mu"], x["tau"], fit, "best")
    print(f"RESULT fit: g {x['g']:.3f} (height {1e3*pr.hull0[:,2].max()*x['g']:.1f} mm), E {best['E']/1e3:.1f} kPa, nu {x['nu']:.3f}, mu {x['mu']:.2f}, tau {x['tau']:.3f} | force rms {best['rF']:.2f} N, shape rms {1e3*best['rS']:.2f} mm, J {best['J']:.2f} (start J {start['J']:.2f}); evaluations {pr.n_eval}")
    out = dict(x=json.dumps(x), E=best["E"])
    sets = [("best", x)] + ([("seq", dict(zip(("g", "nu", "mu", "tau"), [float(v) for v in a.compare.split(",")])))] if a.compare else [])
    for name, y in sets:
        E = pr.evaluate(y["g"], y["nu"], y["mu"], y["tau"], fit, name)["E"]
        v = pr.evaluate(y["g"], y["nu"], y["mu"], y["tau"], val, name + "-val")
        for p in fit + val:
            per = (pr.evaluate(y["g"], y["nu"], y["mu"], y["tau"], fit, name) if p in fit else v)["per"][p]
            Fp = E / a.E0 * per["Fs"]; u = per["use"]; k = int(np.argmin(per["tipz"]))
            print(f"  {name:4s} poke {p} ({'fit' if p in fit else 'val'}): E {E/1e3:.1f} kPa | force rms {np.sqrt(np.mean(np.sum((Fp[u]-per['Fm'][u])**2,1))):5.2f} N | peak predicted {Fp[k,2]:5.1f} N, measured {per['Fm'][k,2]:5.1f} N ({100*(Fp[k,2]/per['Fm'][k,2]-1):+.0f} %) | shape rms {1e3*np.sqrt(per['d2'].mean()):.2f} mm")
            out[f"{name}_p{p}_Fm"] = per["Fm"]; out[f"{name}_p{p}_Fp"] = Fp; out[f"{name}_p{p}_tipz"] = per["tipz"]; out[f"{name}_p{p}_use"] = u
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); np.savez_compressed(a.out + ".npz", **out); print("saved", a.out + ".npz")


if __name__ == "__main__":
    main()
