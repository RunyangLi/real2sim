"""Physical identification on one PokeFlex take with a fixed (dataset) mesh.

Forward model  tetrahedral FEM replay of the recorded pokes (poke_sim), cached per simulation setting and poke.
Force model    F(t) = s * [relaxation kernel convolved with the elastic force rate]; E = s * E0 in closed form.
Evaluator      force rms [N]; surface distance (dataset mesh points -> simulated surface); tracking error on the
               dataset's tracked mesh vertices; silhouette IoU.   J = (rF/3 N)^2 + (rS/2 mm)^2 + (rT/3 mm)^2
"""
import os, time
import multiprocessing as mp
import numpy as np
from scipy.spatial import cKDTree

E0 = 37000.0
SIG_F, SIG_S, SIG_T = 3.0, 0.002, 0.003
SIG_H = 0.010
DEFAULT_SIM = dict(nu=0.1, mu=0.5, delta=0.0, skin=1.0, rho=1.0, fl=-1.0, al=0.0)
GRIDS = dict(nu=[0.0, 0.1, 0.2, 0.3, 0.4], mu=[0.1, 0.3, 0.5, 0.7, 0.9], delta=[0.0, 0.004, 0.008, 0.012, 0.016],
             skin=[1.0, 3.0, 10.0, 30.0], rho=[1.0, 3.0], fl=[0.1, 0.2, 0.3, 0.5])
G1 = np.round(np.arange(0.05, 0.76, 0.05), 2); T1 = np.round(np.geomspace(0.003, 3.0, 13), 4)
G2 = np.round(np.arange(0.05, 0.51, 0.05), 2); T2 = np.array([3.0, 10.0, 30.0, 100.0])
G3 = np.round(np.arange(0.0, 0.81, 0.1), 2); TS = (float(T1[0]), float(T1[4]), float(T1[8]))   # spectrum: 3 ms, 30 ms, 0.3 s


def _nanmean(v):
    v = [x for x in v if np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def _job(a):
    import poke_sim as PS
    V, T, fixed, rho, surf, skin_tets, tip, sp, device, path, substeps, iters = a
    ts = np.where(skin_tets, sp["skin"], 1.0) if sp["skin"] != 1.0 else None
    t0 = time.time()
    r = PS.simulate_poke(V, T, E0, sp["nu"], tip, 0.010, fixed, density=rho * sp["rho"], substeps=substeps, iters=iters, settle_frames=3,
                         friction=sp["mu"], device=device, rod_shape="cylinder", keep=surf, tet_scale=ts,
                         floor_mu=(sp["fl"] if sp.get("fl", -1.0) >= 0 else None))
    np.savez_compressed(path, Fe=r["force"].astype(np.float32), X=r["x"].astype(np.float32), minJ=r["minJ"], res=r["residual"], sec=time.time() - t0)
    return path


class Problem:
    def __init__(self, take, frames, tracks=None, mesh_dir=None, cell=0.005, mass=0.140, out="out/agent", device=None, workers=4,
                 substeps=20, iters=40):
        import warp as wp
        import poke_sim as PS
        from poke_real import load_take, box_mesh_from_hull
        from poke_obj import split_by_force
        self.tk = load_take(take); self.out = out; self.workers = workers; self.substeps = substeps; self.iters = iters
        self.device = device or ("cuda:0" if wp.is_cuda_available() else "cpu"); self.mesh_dir = mesh_dir
        os.makedirs(out + "/cache", exist_ok=True)
        self.V, self.T, self.info = box_mesh_from_hull(self.tk["hull"], cell)
        self.rho0 = mass / PS.TetElastic(self.V, self.T).vol.sum()
        self.fixed = self.V[:, 2] < 1e-6; self.z_top = float(self.V[:, 2].max())
        T = self.T; f = np.concatenate([T[:, [0, 1, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 3]], T[:, [1, 2, 3]]])
        _, idx, cnt = np.unique(np.sort(f, 1), axis=0, return_index=True, return_counts=True)
        tri = f[idx[cnt == 1]]                                           # boundary faces
        self.surf = np.unique(tri); loc = -np.ones(len(self.V), int); loc[self.surf] = np.arange(len(self.surf)); self.tri = loc[tri]
        skin = np.zeros(len(self.V), bool); skin[self.surf] = True; skin &= self.V[:, 2] > 1e-6
        self.skin_tets = skin[T].any(1)                                  # tets touching the free surface (not the base)
        ns = len(self.surf); t = self.tri
        e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [0, 2]]]), 1), axis=0)
        self.sidx = np.concatenate([np.repeat(np.arange(ns)[:, None], 3, 1), t, np.c_[e, e[:, 1]]])
        self.sw = np.concatenate([np.tile([1.0, 0.0, 0.0], (ns, 1)), np.full((len(t), 3), 1.0 / 3.0), np.tile([0.5, 0.5, 0.0], (len(e), 1))])
        self.runs = split_by_force(self.tk["F"][:, 2]); self.pts = np.load(frames)["pts"]; self.n = len(self.tk["F"])
        self.trk = dict(np.load(tracks)) if tracks and os.path.exists(tracks) else None
        self.off = self.rest_offsets()
        self._shape = {}; self.drop = None; self.drop_sets = {}; self._dcache = {}; self.drop_workers = 8

    def rest_offsets(self, zmax=0.075, rad=0.038):
        """Horizontal shift of the body before each poke relative to frame 0: rounded-box pose fitted to the lower part of the dataset surface."""
        import drop_data as DD
        H = 0.99 * 0.5 * np.asarray(self.info["ext"], float); R0, t0, _, _ = DD.init_pose(self.pts[0], H, rad, n=4000)
        low = lambda j: DD.fit_pose(self.pts[j][self.pts[j][:, 2] < zmax], H, rad, R0, t0)
        ref = low(0)[1]; off = np.zeros((len(self.runs), 3)); self.yaw = np.zeros(len(self.runs)); self.ref = np.r_[ref[:2], 0.0]
        for i, (a, b) in enumerate(self.runs):
            fr = [j for j in range(a - 3, a) if j >= 0] or [0]; fits = [low(j) for j in fr]
            off[i, :2] = np.median([f[1] for f in fits], axis=0)[:2] - ref[:2]
            Rr = fits[-1][0] @ R0.T; self.yaw[i] = np.degrees(np.arctan2(Rr[1, 0], Rr[0, 0]))
        return off

    def placed(self, p, al):
        """Mesh nodes for poke p: al 0 = frame-0 pose, 1 = shifted, 2 = shifted and turned about the vertical axis through the body centre."""
        if al <= 0:
            return self.V
        V = self.V
        if al >= 2:
            c, s = np.cos(np.radians(self.yaw[p - 1])), np.sin(np.radians(self.yaw[p - 1]))
            V = (V - self.ref) @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) + self.ref
        return V + self.off[p - 1]

    # ---------------------------------------------------------------- simulation cache
    def samples(self, X):
        """Points on the simulated surface: nodes, face centres and edge midpoints."""
        return (X[self.sidx] * self.sw[:, :, None]).sum(1)

    def key(self, sp):
        return "nu%g_mu%g_d%g_s%g_r%g" % (sp["nu"], sp["mu"], 1e3 * sp["delta"], sp["skin"], sp["rho"]) + ("_f%g" % sp["fl"] if sp.get("fl", -1.0) >= 0 else "") + ({0: "", 1: "_al", 2: "_al2"}[int(sp.get("al", 0.0))])

    def path(self, sp, p):
        return f"{self.out}/cache/{self.key(sp)}_p{p}.npz"

    def ensure(self, sps, pokes):
        jobs = {}
        for sp in sps:
            for p in pokes:
                if not os.path.exists(self.path(sp, p)):
                    i0, i1 = self.runs[p - 1]; tip = self.tk["tip"][i0 : i1 + 1].copy(); tip[:, 2] -= sp["delta"]
                    jobs[self.path(sp, p)] = (self.placed(p, int(sp.get("al", 0.0))), self.T, self.fixed if sp.get("fl", -1.0) < 0 else np.zeros(len(self.V), bool), self.rho0, self.surf, self.skin_tets, tip, dict(sp), self.device,
                                              self.path(sp, p), self.substeps, self.iters)
        jobs = list(jobs.values())
        if jobs:
            t0 = time.time()
            if self.workers > 1 and len(jobs) > 1:
                with mp.get_context("spawn").Pool(min(self.workers, len(jobs))) as pool:
                    pool.map(_job, jobs)
            else:
                for j in jobs:
                    _job(j)
            print(f"   simulated {len(jobs)} poke replays in {time.time()-t0:.0f} s", flush=True)
        return len(jobs)

    # ---------------------------------------------------------------- force model
    def frames_of(self, pokes):
        return np.concatenate([np.arange(self.runs[p - 1][0], self.runs[p - 1][1] + 1) for p in pokes])

    def measured(self, pokes):
        Fm = np.zeros((self.n, 3))
        for p in pokes:
            i0, i1 = self.runs[p - 1]; Fm[i0 : i1 + 1] = self.tk["F"][i0 : i1 + 1] - self.tk["F"][max(i0 - 3, 0) : i0 + 2].mean(0)
        return Fm

    def fit_force(self, sp, nrelax, fit, pokes, dt=1.0 / 30.0):
        """Relaxation over the whole take (all pokes in one time line): G(t) = 1 - sum g_i + sum g_i exp(-t/tau_i).
        Returns the least-squares stiffness scale s, the terms, the prediction and the near-optimal ranges."""
        Fe = np.zeros((self.n, 3))
        for p in pokes:
            i0, i1 = self.runs[p - 1]; Fe[i0 : i1 + 1] = np.load(self.path(sp, p))["Fe"]
        Fm = self.measured(pokes); fr = self.frames_of(fit)
        dF = np.diff(np.vstack([np.zeros((1, 3)), Fe]), axis=0)
        lag = np.maximum(np.arange(self.n)[:, None] - np.arange(self.n)[None, :], 0) * dt
        A = {float(t): (t / dt) * (1.0 - np.exp(-dt / t)) * (np.tril(np.exp(-lag / t)) @ dF) for t in np.r_[T1, T2]}   # Fe linear between frames

        def pred(terms):
            F = (1.0 - sum(g for g, _ in terms)) * Fe + sum(g * A[float(t)] for g, t in terms) if terms else Fe.copy()
            F[F[:, 2] < 0] = 0.0                                         # contact cannot pull
            return F

        if nrelax == 0:
            cands = [()]
        elif nrelax == 1:
            cands = [((g, t),) for g in G1 for t in T1]
        elif nrelax == 3:                                                 # broad spectrum: fixed times, fitted weights
            cands = [((g1, TS[0]), (g2, TS[1]), (g3, TS[2])) for g1 in G3 for g2 in G3 for g3 in G3 if g1 + g2 + g3 <= 0.9 + 1e-9]
        else:
            cands = [((g, t), (g2, t2)) for g in G1 for t in T1 for g2 in G2 for t2 in T2 if g + g2 <= 0.9]
        allr = []
        for terms in cands:
            X = pred(terms)[fr]; Y = Fm[fr]; den = float((X * X).sum())
            s = max(float((X * Y).sum()) / den, 0.0) if den > 0 else 0.0
            allr.append((float(np.sqrt(np.mean(np.sum((s * X - Y) ** 2, 1)))), s, terms))
        best = min(allr, key=lambda a: a[0]); near = [a for a in allr if a[0] <= 1.05 * best[0]]
        if self.drop is not None and self.drop_sets.get("train"):
            best, near = self.joint_pick(sp, allr)
        ginf = lambda a: 1.0 - sum(g for g, _ in a[2])
        rng = dict(n=len(near), E_inst=[min(a[1] for a in near) * E0, max(a[1] for a in near) * E0],
                   E_inf=[min(a[1] * ginf(a) for a in near) * E0, max(a[1] * ginf(a) for a in near) * E0])
        if nrelax >= 1:
            rng["g1"] = [min(a[2][0][0] for a in near), max(a[2][0][0] for a in near)]; rng["tau1"] = [min(a[2][0][1] for a in near), max(a[2][0][1] for a in near)]
        if nrelax >= 2:
            rng["g2"] = [min(a[2][1][0] for a in near), max(a[2][1][0] for a in near)]; rng["tau2"] = [min(a[2][1][1] for a in near), max(a[2][1][1] for a in near)]
        if nrelax >= 3:
            rng["g3"] = [min(a[2][2][0] for a in near), max(a[2][2][0] for a in near)]
        return dict(s=best[1], terms=best[2], Fp=best[1] * pred(best[2]), Fm=Fm, Fe=Fe, rng=rng)

    # ---------------------------------------------------------------- dropping takes
    def attach_drops(self, dp, sets, workers=8):
        self.drop = dp; self.drop_sets = dict(sets); self.drop_workers = workers
        dp.run_metrics([(0, dict(E=E0, nu=0.1, terms=(), mu_f=0.5))], 1)       # compiles the CPU kernels once, in this process

    def drop_metrics(self, sp, cands, drops):
        """Drop replays for (E, terms) candidates with this simulation setting's Poisson ratio and table friction; cached."""
        mu_f = sp["fl"] if sp.get("fl", -1.0) >= 0 else 0.5; todo = {}; keys = []
        for E, terms in cands:
            th = dict(E=float(E), nu=float(sp["nu"]), terms=tuple((float(g), float(t)) for g, t in terms), mu_f=float(mu_f))
            for i in drops:
                k = (round(th["E"]), th["nu"], th["terms"], th["mu_f"], i); keys.append(k)
                if k not in self._dcache:
                    todo[k] = (i, th)
        if todo:
            t0 = time.time(); res = self.drop.run_metrics(list(todo.values()), self.drop_workers)
            for k, m in zip(todo, res):
                self._dcache[k] = {q: m[q] for q in ("ok", "rH", "rD", "apex")}
            print(f"   simulated {len(todo)} drops in {time.time()-t0:.0f} s", flush=True)
        it = iter(keys)
        return [[self._dcache[next(it)] for _ in drops] for _ in cands]

    def joint_pick(self, sp, allr, tol=1.15, nmax=128):
        """Among relaxation candidates whose poke force rms is within `tol` of the best, the one with the lowest
        (force rms / SIG_F)^2 + sum over fitted drops (centre-height rms / SIG_H)^2; near-optimal = within 10 % of that."""
        allr = sorted(allr, key=lambda a: a[0]); c = [a for a in allr if a[0] <= tol * allr[0][0]]
        if len(c) > nmax:
            c = c[:48] + [c[i] for i in np.unique(np.linspace(48, len(c) - 1, nmax - 48).astype(int))]
        M = self.drop_metrics(sp, [(a[1] * E0, a[2]) for a in c], self.drop_sets["train"])
        J = [(a[0] / SIG_F) ** 2 + sum((m["rH"] / SIG_H) ** 2 for m in ms) for a, ms in zip(c, M)]
        k = int(np.argmin(J))
        return c[k], [a for a, j in zip(c, J) if j <= 1.1 * J[k]]

    # ---------------------------------------------------------------- shape and tracking
    def shape(self, sp, p, exclude=0.030):
        k = (self.key(sp), p)
        if k in self._shape:
            return self._shape[k]
        d = np.load(self.path(sp, p)); X = d["X"].astype(float); i0, i1 = self.runs[p - 1]; tip = self.tk["tip"][i0 : i1 + 1]
        S = [self.samples(x) for x in X]; trees = {}; dd, te, tn = [], [], []
        for j in range(len(X)):
            trees[j] = cKDTree(S[j]); Pd = self.pts[i0 + j]
            m = (np.hypot(Pd[:, 0] - tip[j, 0], Pd[:, 1] - tip[j, 1]) > exclude) & (Pd[:, 2] > 0.008)
            dd.append(trees[j].query(Pd[m])[0])
            if self.trk is not None:
                r = int(self.trk["ref"][i0 + j]) - i0
                if 0 <= r < j:
                    Pr = self.trk["Pref"][i0 + j].astype(float); Pt = self.trk["Pt"][i0 + j].astype(float)
                    m = (np.hypot(Pt[:, 0] - tip[j, 0], Pt[:, 1] - tip[j, 1]) > exclude) & (Pr[:, 2] > 0.008)
                    q = trees[r].query(Pr[m])[1]
                    te.append(np.linalg.norm((S[j][q] - S[r][q]) - (Pt[m] - Pr[m]), axis=1)); tn.append(np.linalg.norm(Pt[m] - Pr[m], axis=1))
        kd = int(np.argmin(tip[:, 2])); Pd = self.pts[i0 + kd]; Sd = S[kd]
        ro = np.hypot(Pd[:, 0] - tip[kd, 0], Pd[:, 1] - tip[kd, 1]); rs = np.hypot(Sd[:, 0] - tip[kd, 0], Sd[:, 1] - tip[kd, 1]); gap = {}
        for name, lo, hi in (("near", 0.015, 0.040), ("far", 0.050, 0.080)):
            mo = (ro >= lo) & (ro < hi) & (Pd[:, 2] > 0.06); ms = (rs >= lo) & (rs < hi)
            gap[name] = 1e3 * (np.percentile(Pd[mo, 2], 90) - np.percentile(Sd[ms, 2], 99)) if mo.sum() > 3 and ms.sum() > 3 else float("nan")
        out = dict(d=np.concatenate(dd), t=np.concatenate(te) if te else np.zeros(0), tn=np.concatenate(tn) if tn else np.zeros(0),
                   minJ=float(d["minJ"].min()), gap=gap)
        self._shape[k] = out
        return out

    # ---------------------------------------------------------------- evaluator
    def evaluate(self, spec, fit=(1, 2), sets=None):
        sp = spec["sim"]; sets = sets or {"train": (1, 2), "val": (3,)}
        pokes = sorted(set(p for Q in sets.values() for p in Q) | set(fit))
        self.ensure([sp], pokes)
        fm = self.fit_force(sp, spec["relax"], fit, pokes)
        out = dict(E=fm["s"] * E0, E_inf=fm["s"] * E0 * (1.0 - sum(g for g, _ in fm["terms"])), terms=[[float(g), float(t)] for g, t in fm["terms"]],
                   rng=fm["rng"], sets={}, Fp=fm["Fp"], Fm=fm["Fm"], Fe=fm["Fe"])
        for name, Q in sets.items():
            fr = self.frames_of(Q); R = fm["Fp"][fr] - fm["Fm"][fr]; rF = float(np.sqrt(np.mean(np.sum(R**2, 1))))
            sh = [self.shape(sp, p) for p in Q]; d = np.concatenate([s["d"] for s in sh]); t = np.concatenate([s["t"] for s in sh]); tn = np.concatenate([s["tn"] for s in sh])
            rS = float(np.sqrt(np.mean(d**2))); rT = float(np.sqrt(np.mean(t**2))) if len(t) else float("nan")
            J = (rF / SIG_F) ** 2 + (rS / SIG_S) ** 2 + ((rT / SIG_T) ** 2 if len(t) else 0.0)
            ph = dict(shallow=[], deep=[], unload=[]); peaks = []
            for p in Q:
                i0, i1 = self.runs[p - 1]; z = self.tk["tip"][i0 : i1 + 1, 2] - sp["delta"]; kd = int(np.argmin(z)); dep = self.z_top - z
                r = (fm["Fp"] - fm["Fm"])[i0 : i1 + 1, 2]; load = np.arange(len(z)) <= kd
                ph["shallow"] += list(r[load & (dep > 0) & (dep < 0.025)]); ph["deep"] += list(r[load & (dep >= 0.025)]); ph["unload"] += list(r[~load])
                pm = fm["Fm"][i0 : i1 + 1, 2].max(); peaks.append(round(float(100.0 * (fm["Fp"][i0 : i1 + 1, 2].max() / pm - 1.0)), 1))
            out["sets"][name] = dict(J=float(J), rF=rF, dist=float(1e3 * d.mean()), rS=1e3 * rS, track=float(1e3 * t.mean()) if len(t) else float("nan"), rT=1e3 * rT,
                                     obs_motion=float(1e3 * tn.mean()) if len(tn) else float("nan"),
                                     bias={k: (float(np.mean(v)) if len(v) else float("nan")) for k, v in ph.items()}, peak_err_pct=peaks,
                                     gap_near=_nanmean([s["gap"]["near"] for s in sh]), gap_far=_nanmean([s["gap"]["far"] for s in sh]),
                                     minJ=min(s["minJ"] for s in sh))
        if self.drop is not None:
            for n in sets:
                if self.drop_sets.get(n):
                    ms = self.drop_metrics(sp, [(out["E"], [tuple(t) for t in out["terms"]])], self.drop_sets[n])[0]; s = out["sets"][n]
                    s["J_poke"] = s["J"]; s["J"] = float(s["J"] + sum((m["rH"] / SIG_H) ** 2 for m in ms))
                    s["drop"] = dict(ids=[i + 1 for i in self.drop_sets[n]], ok=[bool(m["ok"]) for m in ms], rH=[1e3 * m["rH"] for m in ms],
                                     rD=[1e3 * m["rD"] for m in ms], apex=[1e3 * m["apex"] for m in ms])
        return out

    def evaluate_cv(self, spec, fit=(1, 2), val=(3,), test=(4,)):
        """Leave-one-drop-out: J_val = mean over folds of [val pokes + left-out drop], each fold's material fitted on the fit pokes and the
        other drops. J_train, the reported material and the test pokes use the material fitted on the fit pokes and all drops."""
        drops = tuple(sorted(set(i for v in self.drop_sets.values() for i in v))); keep = dict(self.drop_sets); folds = []
        try:
            self.drop_sets = {"train": drops}
            out = Problem.evaluate(self, spec, fit=fit, sets={"train": fit, "valp": val, "test": test})   # val pokes stay in the time line
            for k in drops:
                self.drop_sets = {"train": tuple(i for i in drops if i != k), "val": (k,)}
                ek = Problem.evaluate(self, spec, fit=fit, sets={"val": val})
                folds.append(dict(ek["sets"]["val"], E=ek["E"], E_inf=ek["E_inf"], terms=ek["terms"]))
        finally:
            self.drop_sets = keep
        v = dict(folds[0]); m = lambda q: float(np.mean([f[q] for f in folds]))
        for q in ("J", "J_poke", "rF"):
            v[q] = m(q)
        v["bias"] = {b: float(np.mean([f["bias"][b] for f in folds])) for b in folds[0]["bias"]}
        v["peak_err_pct"] = [round(float(x), 1) for x in np.mean([f["peak_err_pct"] for f in folds], axis=0)]
        v["drop"] = dict(ids=[f["drop"]["ids"][0] for f in folds], ok=[f["drop"]["ok"][0] for f in folds], rH=[f["drop"]["rH"][0] for f in folds],
                         rD=[f["drop"]["rD"][0] for f in folds], apex=[f["drop"]["apex"][0] for f in folds])
        v["folds"] = [dict(drop=f["drop"]["ids"][0], J=f["J"], E=f["E"], E_inf=f["E_inf"], terms=f["terms"]) for f in folds]
        out["sets"] = {"train": out["sets"]["train"], "val": v, "test": out["sets"]["test"]}
        return out

    # ---------------------------------------------------------------- silhouette IoU (evaluation only)
    def iou(self, sp, pokes, step=2, res=0.002, npx=176):
        from PIL import Image, ImageDraw
        from poke_obj import read_obj
        from poke_real import P as PW
        import glob
        objs = sorted(glob.glob(os.path.join(self.mesh_dir, "*.obj")))
        yfl = read_obj(objs[0])[0][:, 1].min() * 1e-3
        c = self.V[:, :2].mean(0); lo = np.array([c[0] - 0.5 * npx * res, c[1] - 0.5 * npx * res, -0.02])

        def sil(Vp, tri, ax):
            img = Image.new("1", (npx, npx)); dr = ImageDraw.Draw(img); uv = (Vp[:, ax] - lo[ax]) / res
            for a, b, cc in uv[tri]:
                dr.polygon([tuple(a), tuple(b), tuple(cc)], fill=1)
            return np.asarray(img, bool)

        vals = []
        for p in pokes:
            X = np.load(self.path(sp, p))["X"].astype(float); i0, i1 = self.runs[p - 1]
            for j in range(0, len(X), step):
                Vo, Fo = read_obj(objs[i0 + j]); Vo = Vo * 1e-3; Vo[:, 1] -= yfl; Vo = Vo @ PW.T
                for ax in ([0, 2], [1, 2], [0, 1]):
                    a = sil(Vo, Fo, ax); b = sil(X[j], self.tri, ax); vals.append((a & b).sum() / max((a | b).sum(), 1))
        return float(100.0 * np.mean(vals))
