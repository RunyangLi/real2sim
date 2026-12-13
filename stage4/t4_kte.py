"""Stage 4 fix check (hydrostatic states, so the three principal tangents are equal and kte is the loading-direction tangent): the mass-scaling tangent kte of k_tets_v4 on the hysteresis unloading branch against a finite-difference tangent
of the nominal stress (uniaxial strain, one tet, CPU). Writes t4_kte.json."""
import sys, json, numpy as np
sys.path[:0] = ["/home/claude/stage4", "/home/claude/stage3", "/home/claude/stage2"]
import warp as wp
wp.config.quiet = True
import s4_var as S4
d = "cpu"; Xr = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]]); VOL = 1e-6 / 6
z = lambda shape, dt_: wp.zeros(shape, dtype=dt_, device=d)


class One:
    def __init__(self, n, H, s, sp=6000.0, ep=0.04, eta=1.0, dd=1.0):
        self.n = n; ti = np.zeros(n, np.int32); et = sp * (1 / ep + eta)
        self.LA = S4.law_arrays(1, ti, d, 1, eta, dd, et, H, s, sp, ep)
        self.T = wp.array(np.arange(4 * n).reshape(n, 4).astype(np.int32), dtype=wp.int32, device=d)
        self.Dmi = wp.array(np.repeat(100.0 * np.eye(3)[None], n, 0), dtype=wp.mat33d, device=d); self.vol = wp.array(np.full(n, VOL), dtype=wp.float64, device=d)
        self.hm = wp.array(np.full(n, sp), dtype=wp.float64, device=d); self.ha = wp.array(np.full(n, ep), dtype=wp.float64, device=d)
        self.kte = z(n, wp.float64); self.base = None

    def eval(self, lam):
        x = np.concatenate([Xr @ np.diag([l0, l0, l]).T for l0, l in zip(self.base if self.base is not None else np.ones(len(lam)), lam)]); f = z(4 * self.n, wp.vec3d)
        wp.launch(S4.k_tets_v4, dim=self.n, inputs=[wp.array(x, dtype=wp.vec3d, device=d), self.T, self.Dmi, self.vol, wp.float64(0), wp.float64(0), wp.float64(1), 0,
                                                   wp.array(np.zeros((self.n, 1)), dtype=wp.float64, device=d), wp.array([0.0], dtype=wp.float64, device=d),
                                                   wp.array([0.0], dtype=wp.float64, device=d), z(self.n, wp.mat33d), z((self.n, 1), wp.mat33d), f,
                                                   wp.array(np.full(self.n, 1e9), dtype=wp.float64, device=d), z(self.n, wp.int32), wp.array(np.full(self.n, 1e9), dtype=wp.float64, device=d),
                                                   0, 1, self.hm, self.ha, wp.float64(0.05), z(1, wp.float64), self.kte, z(self.n, wp.int32), z((1, 1, 2), wp.float64), 0, 1,
                                                   self.LA["law"], self.LA["eta"], self.LA["dd"], self.LA["et"], self.LA["hh"], self.LA["hs"], self.LA["wmax"], self.LA["kap"]], device=d)
        fa = f.numpy().reshape(self.n, 4, 3); return -fa[:, 3, 2] / (100.0 * VOL), self.kte.numpy().copy()


res = {}
for H, s in ((0.4, 1.0), (0.4, 4.0), (0.6, 4.0), (0.8, 1.0)):
    lmax = 0.6; lu = np.linspace(0.62, 0.95, 34); h = 1e-6

    def fresh(l_):                                                                                    # new tets, hydrostatic F = diag(l, l, l3): loaded to 0.6 (sets Wmax), then one unloading state
        o = One(len(lu), H, s); o.base = np.full(len(lu), lmax); o.eval(np.full(len(lu), lmax)); o.base = lu; return o.eval(l_)
    P0, kt = fresh(lu); P1, _ = fresh(lu + h); Pm, _ = fresh(lu - h)
    kt = kt - 0.0                                                                                     # kte = max over the three principal directions
    fd = (P1 - Pm) / (2 * h); r = kt / fd
    res[f"H{H}_s{s}"] = dict(kte_over_fd_min=float(r.min()), kte_over_fd_max=float(r.max()), fd_max_Pa=float(fd.max()), kte_max_Pa=float(kt.max()))
    print(H, s, res[f"H{H}_s{s}"])
json.dump(res, open("/home/claude/stage4/t4_kte.json", "w"), indent=1)
