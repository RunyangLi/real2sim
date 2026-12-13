"""Replay of the PokeFlex dropping takes and comparison with the dataset meshes.

Start state   rigid flight fitted to the frames before the first impact (centre, velocity from the drag model; orientation and spin
              from the last pre-impact poses). The simulation starts at the last frame that is clear of the floor and runs to the
              last flight frame before the second impact.
Comparison    centre height per frame (dataset: centre of the fitted rounded box; simulation: centre of mass)  -> rH (objective)
              distance from the dataset surface points to the simulated surface (exact point-to-triangle)        -> rD (reported)
"""
import os
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
import drop_data as DD
import drop_sim as DS

_DATA = {}


def _init_cpu():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""                                  # drop replays run on CPU cores; keep the GPU for the pokes


def _job(a):
    """One replay in a worker process (module-level so it can be pickled)."""
    mesh, mass, th, st, n_frames, g_eff, k, dt, wc = a
    M = np.load(mesh); sim = DS.DropSim(M["V"], M["T"], mass, tri=M["tri"]); sf = th.get("skin_frac", 0.0)
    dt = min(dt, 0.4 * sim.dt_stable(th["E"], th["nu"], sf))
    r = sim.run(th["E"], th["nu"], th["terms"], th["mu_f"], st["c"], st["R"], st["v"], st["w"], n_frames, z_floor=st["zf"] + th.get("dz", 0.0),
                g_eff=g_eff, kdrag=k, dt=dt, wc=min(wc, 0.9 / dt), skin_frac=sf)
    m = sim.masses(sf)
    return dict(x=r["x"].astype(np.float32), t=r["t"], fn=r["fn"], e_kin=r["e_kin"], e_el=r["e_el"], com=(r["x"] * m[None, :, None]).sum(1) / m.sum(), tri=sim.tri)


def _job_metrics(b):
    """Replay plus comparison in the worker: centre of mass per frame and surface distance per frame. b = (job, data file, drop index)."""
    a, data, i = b
    try:
        r = _job(a)
        if not np.isfinite(r["x"]).all():
            return dict(ok=False)
        if data not in _DATA:
            _DATA[data] = DD.load_drops(data)
        P = _DATA[data][i]["pts"]; j0 = a[3]["j0"]
        d = np.array([np.sqrt(np.mean(DS.surface_dist(P[j0 + k], r["x"][k].astype(float), r["tri"]) ** 2)) for k in range(len(r["x"]))])
        return dict(ok=True, com=r["com"], d=d)
    except Exception as e:                                                   # unstable or out-of-range parameters: report as failed
        return dict(ok=False, err=repr(e)[:200])


def run_many(jobs, workers=2, fn=_job):
    import multiprocessing as mp
    if workers <= 1 or len(jobs) <= 1:
        return [fn(j) for j in jobs]
    with mp.get_context("spawn").Pool(min(workers, len(jobs)), initializer=_init_cpu) as pool:
        return pool.map(fn, jobs, chunksize=1)


class DropProblem:
    def __init__(self, data, mesh, poses, flight, mass=0.140, zf=None, dt=2.5e-5, wc=2.0e4):
        self.data = data; self.drops = DD.load_drops(data); self.mesh = mesh; self.mass = mass; self.dt = dt; self.wc = wc
        M = np.load(mesh); self.V, self.T, self.tri = M["V"], M["T"], M["tri"]; self.H, self.RAD = M["H"], float(M["RAD"])
        self.sim = DS.DropSim(self.V, self.T, mass, tri=self.tri)
        Pz = np.load(poses); F = np.load(flight); self.g_eff = float(F["g_eff"]); self.k = float(F["k"])
        zf = F["zf"] if zf is None and "zf" in F.files else (zf if zf is not None else np.zeros(len(self.drops)))
        self.poses = [dict(R=Pz["R%d" % i], t=Pz["t%d" % i], low=Pz["low%d" % i]) for i in range(len(self.drops))]
        self.start = []; self.end = []
        for i, p in enumerate(self.poses):
            segs = [(m, s) for m, s in zip(F["meta"], F["states"]) if m[0] == i]
            j0 = int(segs[0][0][2])                                          # last frame of the first flight segment (clear of the floor)
            a = int(segs[0][0][1]); pos, vel = DD.flight(segs[0][1][:3], segs[0][1][3:], self.g_eff, self.k, j0 - a + 1)
            R0, w0 = self._spin_fit(p["R"][max(a, j0 - 7) : j0 + 1])
            self.start.append(dict(j0=j0, c=pos[-1], v=vel[-1], R=R0, w=w0, zf=float(zf[i])))
            self.end.append(int(segs[1][0][2]) if len(segs) > 1 else len(p["t"]) - 1)   # last flight frame before the second impact

    @staticmethod
    def _spin_fit(R):
        """Constant-spin fit to a run of poses; returns the orientation at the last frame and the spin vector."""
        n = len(R); tj = (np.arange(n) - (n - 1)) / DD.FPS

        def res(x):
            Rl = Rot.from_rotvec(x[:3]).as_matrix() @ R[-1]
            return np.concatenate([Rot.from_matrix(R[j].T @ (Rot.from_rotvec(x[3:] * tj[j]).as_matrix() @ Rl)).as_rotvec() for j in range(n)])

        s = least_squares(res, np.zeros(6))
        return Rot.from_rotvec(s.x[:3]).as_matrix() @ R[-1], s.x[3:]

    def n_frames(self, i, full=False):
        return (len(self.drops[i]["pts"]) if full else self.end[i] + 1) - self.start[i]["j0"]

    def job(self, i, th, n_frames=None):
        return (self.mesh, self.mass, dict(th), self.start[i], n_frames or self.n_frames(i), self.g_eff, self.k, self.dt, self.wc)

    def simulate(self, i, th, n_frames=None):
        return _job(self.job(i, th, n_frames))

    def run_metrics(self, items, workers=2):
        """items: list of (drop index, theta). Returns one dict per item: ok, rH, rD [m], apex error [m], per-frame arrays."""
        res = run_many([(self.job(i, th), self.data, i) for i, th in items], workers, fn=_job_metrics)
        return [self.metrics(i, r) for (i, th), r in zip(items, res)]

    def metrics(self, i, r):
        if not r.get("ok"):
            return dict(ok=False, rH=1.0, rD=1.0, apex=float("nan"))
        j0 = self.start[i]["j0"]; n = len(r["com"]); zo = self.poses[i]["t"][j0 : j0 + n, 2]; zs = r["com"][:, 2]
        k = int(np.argmin(zo))                                               # impact frame in the data
        return dict(ok=True, rH=float(np.sqrt(np.mean((zs[1:] - zo[1:]) ** 2))), rD=float(np.sqrt(np.mean(r["d"][1:] ** 2))),
                    apex=float(zs[k:].max() - zo[k:].max()), zs=zs, zo=zo, d=r["d"])

    # ---------------------------------------------------------------- detailed comparison (final report)
    def distances(self, i, X):
        j0 = self.start[i]["j0"]; P = self.drops[i]["pts"]
        return np.array([np.sqrt(np.mean(DS.surface_dist(P[j0 + k], X[k].astype(float), self.tri) ** 2)) for k in range(len(X))])

    def sim_poses(self, X):
        """Rigid pose of the simulated body per frame (best rotation of the rest mesh onto the nodes, mass weighted)."""
        m = self.sim.m; V0 = self.V - self.sim.com; R = np.zeros((len(X), 3, 3)); c = np.zeros((len(X), 3))
        for k, x in enumerate(X.astype(float)):
            c[k] = (m[:, None] * x).sum(0) / m.sum(); A = ((x - c[k]) * m[:, None]).T @ V0
            U, _, Vt = np.linalg.svd(A); D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]); R[k] = U @ D @ Vt
        return R, c

    def summary(self, i, X=None):
        """Observed (X None) or simulated first-impact summary: vertical and horizontal speed and spin after the impact, apex height."""
        j0 = self.start[i]["j0"]
        if X is None:
            R, c, low = self.poses[i]["R"][j0:], self.poses[i]["t"][j0:], self.poses[i]["low"][j0:]
        else:
            R, c = self.sim_poses(X); low = DD.low_point(R, c, self.H, self.RAD) - self.start[i]["zf"]
        k = 1
        while k < len(low) and low[k] > 0.03:
            k += 1
        a = k
        while a < len(low) and low[a] <= 0.03:
            a += 1
        b = a
        while b + 1 < len(low) and low[b + 1] > 0.03:
            b += 1
        b = min(b, a + 30)
        if b - a < 4:
            return dict(ok=False)
        f = DD.fit_flights([c[a : b + 1]], g_eff=self.g_eff, k=self.k); v = f["states"][0][3:]; w = DD.spin(R[a : b + 1]).mean(0)
        return dict(ok=True, lift=j0 + a, vz_out=float(v[2]), vh_out=float(np.hypot(v[0], v[1])), spin_out=float(np.linalg.norm(w)), w=w, v=v, apex=float(c[a : b + 1, 2].max()))
