"""4B.3 unit tests of s4_var.k_tets_v4 (one tet per load state, CPU) and the 4B.1 law-0 identity against s3_var.k_tets_v3.
Writes t4_unit.json. Material: separable foam sigma_p = 3 kPa, eps_p = 0.08, eta = 1, d = 1, r_t = 1 (E0 = 40.5 kPa) unless stated."""
import sys, json, numpy as np
sys.path[:0] = ["/home/claude/stage4", "/home/claude/stage3", "/home/claude/stage2"]
import warp as wp
wp.config.quiet = True
import s4_var as S4, s3_var as S3
TR = getattr(np, "trapezoid", None) or np.trapz
d = "cpu"; SP, EP, ETA, DD = 3000.0, 0.08, 1.0, 1.0; E0 = SP * (1 / EP + ETA)
Xr = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]]); VOL = 1e-6 / 6


def wprime(l, sp=SP, ep=EP, eta=ETA, dd=DD, et=E0, lmin=0.05):
    l = np.asarray(l, float); out = np.empty_like(l)
    t = l >= 1; out[t] = 0.5 * et * (l[t] - 1 / l[t])
    ll = np.maximum(l[~t], lmin); e = 1 - ll; ex = np.exp(-e / ep)
    p0 = -sp * ((1 - ex) + eta * e + dd * e * e / ll); d2 = sp * (ex / ep + eta + dd * (2 * e - e * e) / ll ** 2); out[~t] = p0 + d2 * (l[~t] - ll)
    return out


class Tets:
    """n independent tets (rest = Xr), persistent history (Wmax, Prony), evaluated at given deformation gradients."""
    def __init__(self, n, law=1, hmu=SP, ha=EP, eta=ETA, dd=DD, et=None, hh=1.0, hs=1.0, mat=1, g=None, taus=(0.003, 0.3), dt=1e-4):
        self.n = n; z = lambda shape, dt_: wp.zeros(shape, dtype=dt_, device=d); self.z = z; self.mat = mat
        self.T = wp.array(np.arange(4 * n).reshape(n, 4).astype(np.int32), dtype=wp.int32, device=d)
        self.Dmi = wp.array(np.repeat(100.0 * np.eye(3)[None], n, 0), dtype=wp.mat33d, device=d); self.vol = wp.array(np.full(n, VOL), dtype=wp.float64, device=d)
        ti = np.zeros(n, np.int32); self.LA = S4.law_arrays(1, ti, d, law, eta, dd, et, hh, hs, hmu, ha)
        self.hm = wp.array(np.full(n, hmu), dtype=wp.float64, device=d); self.ha = wp.array(np.full(n, ha), dtype=wp.float64, device=d)
        nt = 0 if g is None else len(g); self.nt = nt
        self.gt = wp.array(np.tile(g if nt else [0.0], (n, 1)), dtype=wp.float64, device=d)
        self.dec = wp.array([np.exp(-dt / t) for t in taus[:nt]] or [0.0], dtype=wp.float64, device=d)
        self.cf = wp.array([(1 - np.exp(-dt / t)) / (dt / t) for t in taus[:nt]] or [0.0], dtype=wp.float64, device=d)
        self.Sprev = z(n, wp.mat33d); self.hist = z((n, max(nt, 1)), wp.mat33d)

    def eval(self, Fs):
        Fs = np.asarray(Fs, float); x = np.concatenate([Xr @ F.T for F in Fs]); f = self.z(4 * self.n, wp.vec3d); erec = self.z((1, 1, 2), wp.float64)
        wp.launch(S4.k_tets_v4, dim=self.n, inputs=[wp.array(x, dtype=wp.vec3d, device=d), self.T, self.Dmi, self.vol, wp.float64(0), wp.float64(0), wp.float64(1), self.nt,
                                                   self.gt, self.dec, self.cf, self.Sprev, self.hist, f, wp.array(np.full(self.n, 1e9), dtype=wp.float64, device=d),
                                                   self.z(self.n, wp.int32), wp.array(np.full(self.n, 1e9), dtype=wp.float64, device=d), 0, self.mat, self.hm, self.ha,
                                                   wp.float64(0.05), self.z(1, wp.float64), self.z(self.n, wp.float64), self.z(self.n, wp.int32), erec, 0, 1,
                                                   self.LA["law"], self.LA["eta"], self.LA["dd"], self.LA["et"], self.LA["hh"], self.LA["hs"], self.LA["wmax"], self.LA["kap"]], device=d)
        fa = f.numpy().reshape(self.n, 4, 3); P = -np.transpose(fa[:, 1:], (0, 2, 1)) / (100.0 * VOL)
        return P, float(erec.numpy()[0, 0, 0]) / VOL


res = {}
# ------------------------------------------------------------------ uniaxial (lateral stretch 1), hydrostatic, simple shear
lam = np.linspace(1.0, 0.1, 181); tt = Tets(len(lam))
P, _ = tt.eval([np.diag([1, 1, l]) for l in lam]); a = wprime(lam)
res["uniaxial"] = dict(max_rel_err=float(np.max(np.abs(P[:, 2, 2] - a)) / np.max(np.abs(a))), lateral_max_abs_Pa=float(np.abs(P[:, [0, 1], [0, 1]]).max()),
                       monotone=bool(np.all(np.diff(P[:, 2, 2]) < 0)), P_at_0p5_kPa=float(np.interp(0.5, lam[::-1], P[::-1, 2, 2]) / 1e3))
P, _ = Tets(len(lam)).eval([l * np.eye(3) for l in lam])
res["hydrostatic"] = dict(max_rel_err=float(np.max(np.abs(P[:, 0, 0] - a)) / np.max(np.abs(a))), offdiag_max_abs_Pa=float(np.abs(P - P[:, [0], [0]][:, :, None] * np.eye(3)).max()),
                          monotone=bool(np.all(np.diff(P[:, 0, 0]) < 0)))
gam = np.linspace(0, 3, 121); Fsh = [np.array([[1, g_, 0], [0, 1, 0], [0, 0, 1]]) for g_ in gam]; P, _ = Tets(len(gam)).eval(Fsh)
ref = []
for F in Fsh:
    U, s, Vt = np.linalg.svd(F); ref.append(U @ np.diag(wprime(s)) @ Vt)
ref = np.array(ref)
res["shear"] = dict(max_rel_err=float(np.max(np.abs(P - ref)) / np.max(np.abs(ref))), monotone_P12=bool(np.all(np.diff(P[:, 0, 1]) > 0)), P12_at_gamma1_kPa=float(np.interp(1.0, gam, P[:, 0, 1]) / 1e3))
# ------------------------------------------------------------------ rotation invariance and P = dW/dF
rng = np.random.default_rng(1); Fr = [np.eye(3) + 0.3 * rng.standard_normal((3, 3)) for _ in range(20)]; Fr = [F if np.linalg.det(F) > 0.2 else np.eye(3) for F in Fr]
Q = np.linalg.qr(rng.standard_normal((3, 3)))[0]; Q *= np.sign(np.linalg.det(Q))
P1, _ = Tets(20).eval(Fr); P2, _ = Tets(20).eval([Q @ F for F in Fr])
res["rotation"] = dict(max_rel_err=float(np.max(np.abs(P2 - np.einsum("ij,njk->nik", Q, P1))) / np.max(np.abs(P1))))
errs = []
for F in Fr[:8]:
    Pn, _ = Tets(1).eval([F]); G = np.zeros((3, 3)); h = 1e-6
    for i in range(3):
        for j in range(3):
            Fp = F.copy(); Fp[i, j] += h; Fm = F.copy(); Fm[i, j] -= h
            G[i, j] = (Tets(1).eval([Fp])[1] - Tets(1).eval([Fm])[1]) / (2 * h)
    errs.append(np.max(np.abs(G - Pn[0])) / np.max(np.abs(Pn[0])))
res["dWdF"] = dict(max_rel_err=float(max(errs)))
# ------------------------------------------------------------------ hysteresis: dissipation of a uniaxial cycle (Prony off), arbitrary path, continuity
cyc = {}
for H, s_ in ((0.4, 1.0), (0.6, 4.0), (0.8, 1.0), (0.6, 2.0)):
    tt = Tets(1, hh=H, hs=s_); path = np.r_[np.linspace(1, 0.5, 401), np.linspace(0.5, 1, 401)[1:]]; Pz = np.array([tt.eval([np.diag([1, 1, l])])[0][0, 2, 2] for l in path])
    W_in = np.sum(0.5 * (Pz[1:] + Pz[:-1]) * np.diff(path)); W_load = np.sum(0.5 * (Pz[1:401] + Pz[:400]) * np.diff(path[:401]))
    cyc[f"H{H}_s{s_}"] = dict(dissipation_ratio=float(W_in / W_load), expected=(1 - H) * s_ / (s_ + 1))
res["cycle"] = cyc
tt = Tets(1, hh=0.6, hs=2.0); walk = np.clip(1 - np.abs(np.cumsum(rng.standard_normal(3000) * 0.01)), 0.15, 1.0); Win = 0.0; Dmin = 1e9; prevl, prevP = 1.0, 0.0; Wm = 0.0
for l in walk:
    Pz = tt.eval([np.diag([1, 1, l])])[0][0, 2, 2]; Win += 0.5 * (Pz + prevP) * (l - prevl); prevl, prevP = l, Pz
    W = float(-0.0) + float(TR(-wprime(np.linspace(l, 1, 200)), np.linspace(l, 1, 200))) if l < 1 else 0.0; Wm = float(tt.LA["wmax"].numpy()[0])
    Urec = 0.6 * W + 0.4 * Wm / 3.0 * (W / Wm) ** 3 if Wm > 0 else 0.0; Dmin = min(Dmin, Win - Urec)
res["random_path"] = dict(min_dissipation_J_per_m3=float(Dmin), steps=len(walk), work_scale_J_per_m3=float(TR(-wprime(np.linspace(0.15, 1, 200)), np.linspace(0.15, 1, 200))))
tt = Tets(1, hh=0.6, hs=2.0); [tt.eval([np.diag([1, 1, l])]) for l in np.linspace(1, 0.6, 200)]; jumps = []
for k in range(200):
    l = 0.6 + 2e-5 * np.sin(k); P_ = tt.eval([np.diag([1, 1, l])])[0][0, 2, 2]; jumps.append(P_)
jumps = np.abs(np.diff(jumps)); base = abs(wprime(np.array([0.6 + 2e-5]))[0] - wprime(np.array([0.6 - 2e-5]))[0])
res["continuity"] = dict(max_step_Pa=float(jumps.max()), elastic_step_for_same_dl_Pa=float(base))
# ------------------------------------------------------------------ law 0 identity with k_tets_v3 (hyperfoam alpha 12.5, Prony on, float32 path)
Fr2 = [np.eye(3) + 0.25 * rng.standard_normal((3, 3)) for _ in range(30)]; Fr2 = [F if np.linalg.det(F) > 0.3 else np.eye(3) for F in Fr2]
t4 = Tets(30, law=0, hmu=36529.6, ha=12.5, mat=2, g=[0.4, 0.05]); P4 = [t4.eval(Fr2)[0] for _ in range(3)]
n = 30; z = lambda shape, dt_: wp.zeros(shape, dtype=dt_, device=d); Sp = z(n, wp.mat33d); hi = z((n, 2), wp.mat33d); P3 = []
for _ in range(3):
    x = np.concatenate([Xr @ F.T for F in Fr2]); f = z(4 * n, wp.vec3d)
    wp.launch(S3.k_tets_v3, dim=n, inputs=[wp.array(x, dtype=wp.vec3d, device=d), t4.T, t4.Dmi, t4.vol, wp.float64(0), wp.float64(0), wp.float64(1), 2, t4.gt, t4.dec, t4.cf, Sp, hi, f,
                                           wp.array(np.full(n, 1e9), dtype=wp.float64, device=d), z(n, wp.int32), wp.array(np.full(n, 1e9), dtype=wp.float64, device=d), 0, 2,
                                           t4.hm, t4.ha, wp.float64(0.05), z(1, wp.float64), z(n, wp.float64), z(n, wp.int32), z((1, 1, 2), wp.float64), 0, 0], device=d)
    fa = f.numpy().reshape(n, 4, 3); P3.append(-np.transpose(fa[:, 1:], (0, 2, 1)) / (100.0 * VOL))
res["law0_vs_v3"] = dict(max_abs_diff_Pa=float(max(np.abs(a_ - b_).max() for a_, b_ in zip(P4, P3))), scale_Pa=float(np.abs(P3[0]).max()))
json.dump(res, open("/home/claude/stage4/t4_unit.json", "w"), indent=1)
for k, v in res.items():
    print(k, v)
