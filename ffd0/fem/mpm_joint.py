#!/usr/bin/env python3
"""MPM 版的联合辨识：几何还是“四面体网格 + 节点 + FFD”，只把动力学从 FEM 换成 MPM。

做法：粒子嵌在四面体里（固定的重心坐标），位置 = 所在四面体 4 个节点的加权和，体积跟着所在四面体的体积变。
所以粒子的位置和体积都是节点位置的函数：FFD 动节点 → 粒子跟着动 → 梯度从 MPM 传回节点和 FFD 控制点。
粒子怎么撒见 material_points()：真值几何用数据集自己的粒子（抽稀），SAM 3D 几何在网格的细格子占据里放规则点阵。
仿真过程中不再用网格（MPM 用背景网格）。表面点（算轮廓用）当作没有质量的示踪点，跟着 MPM 的速度场走。

网格间距照原代码的规则取：dx = (4π/3)^(1/3) × 粒子第 8 近邻距离的中位数（约每格 8 个粒子），随几何一起缩放，不参与求导。
接口和 fem_joint.JointProblem 一样，所以 fit_joint 和 run_fem_pipeline.py 可以直接用（--sim mpm）。
"""
import numpy as np
from scipy.spatial import cKDTree

import jax
import jax.numpy as jnp

import fem_ffd as FE
import fem_joint as FJ
import mpm_sim as MS

import os

N_SUB_LEVELS = (50, 75, 100, 150, 200, 300, 400)   # 原代码默认每帧 50 个子步，失败就把时间步减半；这里档位分得细一点
CFL = float(os.environ.get("MPM_CFL", "0.8"))      # 0.5 和 0.8 的前向对照结果一样（见 README），取 0.8 省一半子步      # 选子步数用：dt ≤ CFL·dx/c_p
_A, _B = 0.5854101966249685, 0.1381966011250105
GAUSS4 = np.array([[_A, _B, _B, _B], [_B, _A, _B, _B], [_B, _B, _A, _B], [_B, _B, _B, _A]])


def optimal_dx(P, k=8):
    """原代码 lib/volume_utils.compute_optimal_dx：(4π/3)^(1/3) × 第 k 近邻距离的中位数。"""
    d, _ = cKDTree(P).query(P, k=k + 1)
    return float((4.0 * np.pi / 3.0) ** (1.0 / 3.0) * np.median(d[:, -1]))


def material_points(mesh, n_target=8000, pts=None, volume=None, seed=0):
    """在网格里撒 MPM 粒子，并把每个粒子嵌进它所在的四面体（重心坐标）。返回 (idx (N,4), w (N,4), vol0 (N,))。
    pts 给定（真值几何：物体内部的粒子，网格所在的坐标系）：随机抽 n_target 个，每个粒子的体积 = volume / 个数。
    pts 不给（SAM 3D 几何）：在网格的细格子占据里放一个规则点阵，间距取成让粒子数约等于 n_target，每个粒子体积 = 间距³。"""
    rng = np.random.default_rng(seed)
    if pts is not None:
        pts = np.asarray(pts, float)
        if len(pts) > n_target:
            pts = pts[rng.choice(len(pts), n_target, replace=False)]
        vol0 = np.full(len(pts), float(volume) / len(pts))
    else:
        lo, hf, occ = mesh["lo"], mesh["h"] / mesh["sub"], mesh["occ_fine"]
        a = (occ.sum() * hf ** 3 / n_target) ** (1.0 / 3.0)
        ext = np.array(occ.shape) * hf
        ax = [lo[d] + (np.arange(int(np.ceil(ext[d] / a))) + 0.5) * a for d in range(3)]
        pts = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        c = np.floor((pts - lo) / hf).astype(int)
        ok = ((c >= 0) & (c < np.array(occ.shape))).all(1)
        ok[ok] = occ[tuple(c[ok].T)]
        pts, vol0 = pts[ok], np.full(int(ok.sum()), a ** 3)
    idx, w = FE.embed(pts, mesh)
    return idx, w, vol0


class MPMProblem(FJ.JointProblem):
    N_SUB_LEVELS = N_SUB_LEVELS

    def __init__(self, nodes_c, tets, surf_idx, surf_w, c2w, K, z_ground=0.0, n_loss=1500, seed=0, fps=FJ.ORIG["fps"], gravity=FJ.ORIG["gravity"],
                 contact=None, tet_w=None, mat=None, max_sub=N_SUB_LEVELS[-1], rho=1000.0, grid_pad=1.4):
        super().__init__(nodes_c, tets, surf_idx, surf_w, c2w, K, z_ground, n_loss, seed, fps, gravity, contact or FJ.CONTACT, tet_w)
        det = lambda X, idx: np.abs(np.linalg.det(X[idx[:, 1:]] - X[idx[:, :1]]))
        if mat is None:                         # 没给粒子：每个四面体放 4 个高斯点，体积 = 四面体体积 × 填充率 ÷ 4
            nt = len(self.tets)
            tw = np.ones(nt) if self.tet_w is None else self.tet_w
            pt = np.repeat(np.arange(nt), 4)
            self.mat_idx, self.mat_w = self.tets[pt], np.tile(GAUSS4, (nt, 1))
            self.mat_vol0 = tw[pt] / 4.0 * det(self.nodes_c, self.mat_idx) / 6.0
        else:                                   # material_points() 的输出
            self.mat_idx, self.mat_w, self.mat_vol0 = (np.asarray(a) for a in mat)
        self.mat_det0 = det(self.nodes_c, self.mat_idx)
        self.rho, self.max_sub = float(rho), int(max_sub)
        self._geoms, self._mpm = {}, {}
        P, _, S = self.geom(1.0, np.zeros((8, 3)), 2, "all")
        A = np.concatenate([P, S])
        self.dx0 = optimal_dx(P)
        self.G = int(np.ceil(grid_pad * np.linalg.norm(A.max(0) - A.min(0)) / self.dx0)) + 8        # 窗口边长（格数）：按包围盒对角线留余量，物体怎么转都装得下
        self.n_particles = len(P)

    # ---------- 几何：节点 → 粒子、粒子体积、示踪点 ----------
    def _geom_fn(self, n, which):
        key = (n, which)
        if key not in self._geoms:
            X0, Wn = jnp.asarray(self.nodes_c), jnp.asarray(self.W(n))
            R, t = jnp.asarray(self.c2w[:3, :3]), jnp.asarray(self.c2w[:3, 3])
            mi, mw, mv = jnp.asarray(self.mat_idx), jnp.asarray(self.mat_w), jnp.asarray(self.mat_vol0 / self.mat_det0)
            idx, w = (self.loss_idx, self.loss_w) if which == "loss" else (self.surf_idx, self.surf_w)
            idx, w = jnp.asarray(idx), jnp.asarray(w)

            def g(s, D):
                Xw = (s * (X0 + Wn @ D)) @ R.T + t
                V = Xw[mi]                                              # 每个粒子所在四面体的 4 个节点
                P = jnp.einsum("pa,pad->pd", mw, V)
                vol = mv * jnp.abs(jnp.linalg.det(V[:, 1:] - V[:, :1]))   # 粒子体积跟着所在四面体的体积变
                return P, vol, jnp.einsum("pk,pkd->pd", w, Xw[idx])

            self._geoms[key] = (jax.jit(g), jax.jit(lambda s, D, ct: jax.vjp(g, s, D)[1](ct)))
        return self._geoms[key]

    def geom(self, s, D, n, which="loss"):
        return tuple(np.asarray(a) for a in self._geom_fn(n, which)[0](float(s), jnp.asarray(D)))

    def frame_surface(self, x):
        return np.asarray(x)                    # MPM 的 rollout 直接返回表面示踪点

    def _sim(self, m):
        if m not in self._mpm:
            self._mpm[m] = MS.MPMSim(self.n_particles, m, self.G, max_sub=self.max_sub, rho=self.rho, gravity=self.gravity, z_ground=self.z_ground, fps=self.fps)
        return self._mpm[m]

    def n_sub_for(self, s, D, n, E, nu, cfl=CFL):
        """按弹性波速选子步数：dt ≤ cfl·dx/c_p，至少 50（原代码的默认值）。"""
        dx = optimal_dx(self.geom(s, D, n, "loss")[0])
        mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
        need = (1.0 / self.fps) * np.sqrt((lam + 2 * mu) / self.rho) / (cfl * dx)
        return next((v for v in self.N_SUB_LEVELS if v >= need), self.N_SUB_LEVELS[-1])

    # ---------- 仿真（评测用：示踪点 = 全部表面点）----------
    def rollout(self, s, D, n, E, nu, v0, n_frames, n_sub=None):
        P, vol, S = self.geom(s, D, n, "all")
        dx, sim = optimal_dx(P), self._sim(len(S))
        n_sub = n_sub or self.n_sub_for(s, D, n, E, nu)
        while True:
            sim.set_scene(vol, E, nu, dx)
            _, XT, info = sim.rollout(P, np.asarray(v0, float) * s, S, n_frames, n_sub, keep=False)
            if info["ok"] or n_sub >= self.N_SUB_LEVELS[-1]:
                break
            n_sub = next(v for v in self.N_SUB_LEVELS if v > n_sub)
        if not info["ok"]:
            XT = np.concatenate([XT, np.full((n_frames - len(XT),) + XT.shape[1:], np.nan)])
        return XT, n_sub

    # ---------- 损失和敏度 ----------
    def loss_fn(self, n, obs, n_sub, lam_s=0.0005, lam_m=0.0001):
        """和 FEM 版同一个签名：f(s, D, log10E, x_nu, v0, wf) → ((loss, (data, 每帧损失, 每帧最低高度)), 对前 5 个量的梯度)。"""
        w_flow = float(obs.get("w_flow", 0.0)) if "flow" in obs else 0.0
        key = (n, int(obs["dt"].shape[0]), n_sub, w_flow)
        if key in self._losses:
            return self._losses[key]
        T = int(obs["dt"].shape[0])
        geom, geom_vjp = self._geom_fn(n, "loss")
        Rv, tv, K = jnp.asarray(self.w2c[:3, :3]), jnp.asarray(self.w2c[:3, 3]), self.K
        Eg = jnp.asarray(FE.lattice_edges(n))
        cs, cm = lam_s * (n - 1) ** 2 / (len(Eg) * self.L ** 2), lam_m / (n ** 3 * self.L ** 2)
        lo_nu, r_nu = FJ.ORIG["nu_bound"][0], FJ.ORIG["nu_bound"][1] - FJ.ORIG["nu_bound"][0]

        def sil(XT, wf):
            pc = XT @ Rv.T + tv
            uv = jnp.stack([K[0, 0] * pc[..., 0] / pc[..., 2] + K[0, 2], K[1, 1] * pc[..., 1] / pc[..., 2] + K[1, 2]], -1)
            data, per = FE.silhouette_loss(uv, obs, wf)
            if w_flow > 0:
                data = data + w_flow * FE.flow_loss(uv, pc[..., 2], obs, wf)[0]
            return data, per

        def reg(D):
            dE = D[Eg[:, 0]] - D[Eg[:, 1]]
            return cs * jnp.sum(dE * dE) + cm * jnp.sum(D * D)

        sil_vg, reg_vg = jax.jit(jax.value_and_grad(sil, has_aux=True)), jax.jit(jax.value_and_grad(reg))

        def f(s, D, l10E, xnu, v0, wf):
            s, D, v0 = float(s), np.asarray(D, float), np.asarray(v0, float)
            max_f = int(np.asarray(wf).sum())                       # 只仿用得到的那几帧
            E, th = 10.0 ** float(l10E), np.tanh(2.0 / r_nu * float(xnu))
            nu = 0.5 * r_nu * th + lo_nu + 0.5 * r_nu
            P, vol, S = (np.asarray(a) for a in geom(s, jnp.asarray(D)))
            sim = self._sim(len(S))
            sim.set_scene(vol, E, nu, optimal_dx(P))
            _, XT, info = sim.rollout(P, v0 * s, S, max_f, n_sub, keep=True)
            if not info["ok"]:
                nan = float("nan")
                return (nan, (nan, np.zeros(T), np.ones(T))), (nan, np.full_like(D, nan), nan, nan, np.full(3, nan))
            XTp = np.concatenate([XT, np.repeat(XT[-1:], T - max_f, 0)])        # 没用到的帧权重是 0，拿最后一帧占位
            (data, per), gXT = sil_vg(jnp.asarray(XTp), wf)
            out = sim.backward(np.zeros((max_f, len(P), 3)), np.asarray(gXT)[:max_f])
            gs, gD = geom_vjp(s, jnp.asarray(D), (jnp.asarray(out["gx0"]), jnp.asarray(out["gvol"]), jnp.asarray(out["gxt0"])))
            rv, rg = reg_vg(jnp.asarray(D))
            hmin = np.ones(T); hmin[:max_f] = info["hmin"]
            grads = (float(gs), np.asarray(gD) + np.asarray(rg), out["gE"] * E * np.log(10.0), out["gnu"] * (1.0 - th * th), s * out["gv0"].sum(0))
            return (float(data) + float(rv), (float(data), np.asarray(per), hmin)), grads

        self._losses[key] = f
        return f
