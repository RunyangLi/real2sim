#!/usr/bin/env python3
"""几何 + 物理联合辨识（FEM + 四面体网格），流程照 MonoPhysics 原代码 inv_problem.py 的处理方式搭。

沿用原代码的地方（括号里是原代码的位置）：
  - 场景设置：fps、训练帧数、重力、地面（config/jukebox/neohookean.json）
  - 物理参数的写法：E 用 log10、初值 5.0、lr 0.1；ν 用 tanh 约束到 [0, 0.49]、初值 0.25、lr 0.01
    （simulator/estimator.py、simulator/material_utils.py）
  - 初速度也优化，lr 0.02，初值 0；送进仿真前乘上尺度（estimator.init_vel）
  - 整体尺度 s：绕相机中心缩放，lr 0.02；每步之后夹到“第 0 帧不穿地”的最大可行值，并清掉 Adam 动量
    （scene/gaussian_model.py: feasible_scene_scale / clamp_scene_scale_to_ground）
  - 逐步加长：用到的帧数从 4 帧线性加到全部，第 150 次迭代到满，一共 250 次（inv_problem.py: iter_train）
  - 各参数什么时候才开始更新（lib/training_utils.py: step_all_optimizers）：
        速度：用到的帧数 > 1；尺度：帧数 ≥ 3 或已经碰到地面；材料：碰到地面之后再过 1 帧
  - Adam 的 betas = (0.8, 0.98)；前向发散就把子步数加倍重试
换掉的地方：
  - MPM 粒子 → 四面体网格 FEM（稳定 Neo-Hookean，显式积分，罚函数接触）
  - 逐粒子位置 → 网格节点上的 FFD 控制点（和 ffd0 的静态版同一个公式）
  - 原代码的损失有四项、权重都是 1：α 图 L1、Sinkhorn 轮廓、光流（SEA-RAFT）、粒子分布正则（w_img = 0）；
    这里的轮廓损失是包含项 + 覆盖项（点集对掩码，和 ffd0 的静态版相同）；光流项可选（--flow，见 fem_ffd.flow_loss）：
    只用相邻帧的光流，光流用 OpenCV 的 DIS 估（原代码用 SEA-RAFT，还多一项“第 0 帧到第 t 帧”的光流）。
  - 原代码的粒子体积自适应、按重要性搬运粒子（MCMC）、外观优化，这里都没有。
"""
import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

import fem_ffd as FE

ORIG = dict(fps=20.0, n_frames=16, gravity=(0.0, 0.0, -9.81), n_iters=250, n_init_frames=4, full_rollout_at=150,
            init_log10E=5.0, init_nu=0.25, nu_bound=(0.0, 0.49), lr_E=0.1, lr_nu=0.01, lr_vel=0.02, lr_scale=0.02, betas=(0.8, 0.98))
# 接触参数：数据集的地面是“粘”的（原代码地面类型 0）。这几个数是拿“真值几何 + 真值材料”的 FEM 和数据集轨迹对比后选的；
# 试过的几组差别很小（训练帧内平均逐点误差都在 5.1%~5.3% 包围盒对角线）。
CONTACT = dict(omega_c=400.0, zeta_c=0.1, zeta_t=1.0, mu_f=1.0, eps_v=0.05, tau_damp=5.0e-5, rho=1000.0)
N_SUB_LEVELS = (60, 80, 120, 160, 240, 320, 480, 640, 960)


def nu_from_x(x, bound=ORIG["nu_bound"]):   # 原代码 material_utils.constraint
    r = bound[1] - bound[0]
    return 0.5 * r * np.tanh(2.0 / r * x) + bound[0] + 0.5 * r


def x_from_nu(nu, bound=ORIG["nu_bound"]):  # 原代码 material_utils.constraint_inv
    r = bound[1] - bound[0]
    return np.arctanh((nu - bound[0] - 0.5 * r) / (0.5 * r)) * r / 2.0


def build_sim(tets, cidx, cw, z_ground, n_frames, n_sub, fps=ORIG["fps"], gravity=ORIG["gravity"], contact=CONTACT, tet_w=None):
    """simulate(Xw, E, nu, v0) → (每帧节点位置 (n_frames, n, 3)，每帧接触点离地面的最小高度 (n_frames,))。
    第 0 帧是初始状态（静止形状 Xw，整体初速度 v0）。tet_w：每个四面体的填充率（质量和刚度都乘它）。"""
    tets, cidx, cw = jnp.asarray(tets), jnp.asarray(cidx), jnp.asarray(cw)
    tw = jnp.ones(tets.shape[0]) if tet_w is None else jnp.asarray(tet_w)
    rho = contact["rho"]
    dt = 1.0 / fps / n_sub
    kc, cn = contact["omega_c"] ** 2, 2 * contact["zeta_c"] * contact["omega_c"]
    ct = 2 * contact.get("zeta_t", 0.0) * contact["omega_c"]     # 切向粘性阻尼：>0 时接近“粘住”的地面（原代码地面类型 0 = sticky）
    gvec = jnp.asarray(gravity)
    n_pts = cidx.shape[0]

    def edges(x):
        x0 = x[tets[:, 0]]
        return jnp.stack([x[tets[:, 1]] - x0, x[tets[:, 2]] - x0, x[tets[:, 3]] - x0], -1)

    def energy(x, Dm_inv, vol, mu, lam):
        Fm = edges(x) @ Dm_inv
        Ic = jnp.sum(Fm * Fm, (1, 2))
        J = jnp.linalg.det(Fm)
        alpha = 1.0 + mu / lam - mu / (4.0 * lam)
        return jnp.sum(vol * (0.5 * mu * (Ic - 3.0) - 0.5 * mu * jnp.log(Ic + 1.0) + 0.5 * lam * (J - alpha) ** 2))

    def dissipation(v, x, Dm_inv, vol, eta):
        Fm = edges(x) @ Dm_inv
        Fd = edges(v) @ Dm_inv
        Ed = 0.5 * (jnp.swapaxes(Fm, 1, 2) @ Fd + jnp.swapaxes(Fd, 1, 2) @ Fm)
        return 0.5 * eta * jnp.sum(vol * jnp.sum(Ed * Ed, (1, 2)))

    g_el, g_ds = jax.grad(energy), jax.grad(dissipation)

    def pts(x):
        return jnp.einsum("pk,pkd->pd", cw, x[cidx])

    def contact_force(x, v, mp):
        xp, vp = pts(x), pts(v)
        pen = jnp.maximum(z_ground - xp[:, 2], 0.0)
        fn = kc * mp * pen
        act = pen / (pen + 1e-3)
        vt = vp[:, :2]
        ft = -contact["mu_f"] * fn[:, None] * vt / jnp.sqrt(jnp.sum(vt * vt, 1, keepdims=True) + contact["eps_v"] ** 2) - ct * (mp * act)[:, None] * vt
        fp = jnp.concatenate([ft, (fn - cn * mp * act * vp[:, 2])[:, None]], 1)
        return jnp.zeros_like(x).at[cidx].add(cw[:, :, None] * fp[:, None, :])

    def simulate(Xw, E, nu, v0):
        Dm = edges(Xw)
        vol = jnp.abs(jnp.linalg.det(Dm)) / 6.0 * tw
        Dm_inv = jnp.linalg.inv(Dm)
        mass = jnp.zeros(Xw.shape[0]).at[tets].add(rho * vol[:, None] / 4.0)
        mu_l, lam_l = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
        mu, lam = 4.0 / 3.0 * mu_l, lam_l + 5.0 / 6.0 * mu_l
        eta = E * contact["tau_damp"]
        mp = jnp.sum(cw * mass[cidx], 1)                 # 接触点的质量份额跟着所在节点的质量走（轻的节点不会被接触力打飞）
        mp = mp * (jnp.sum(mass) / jnp.sum(mp))

        def sub(state, _):
            x, v = state
            f = -g_el(x, Dm_inv, vol, mu, lam) - g_ds(v, x, Dm_inv, vol, eta) + contact_force(x, v, mp)
            v = v + dt * (f / mass[:, None] + gvec)
            return (x + dt * v, v), None

        @jax.checkpoint          # 反传时每帧重算一遍子步，只存帧边界的状态：内存不随子步数线性涨
        def frame(state, _):
            state, _ = lax.scan(sub, state, None, length=n_sub)
            return state, state[0]

        v_init = jnp.zeros_like(Xw) + v0
        _, xs = lax.scan(frame, (Xw, v_init), None, length=n_frames - 1)
        xs = jnp.concatenate([Xw[None], xs], 0)
        hmin = jnp.min(jnp.einsum("pk,tpkd->tpd", cw, xs[:, cidx])[..., 2], 1) - z_ground
        return xs, hmin

    return simulate


class JointProblem:
    """一个待辨识的物体：网格（参考相机坐标系）+ FFD + 相机 + 观测 + 仿真。"""

    def __init__(self, nodes_c, tets, surf_idx, surf_w, c2w, K, z_ground=0.0, n_loss=1500, seed=0, fps=ORIG["fps"], gravity=ORIG["gravity"], contact=CONTACT, tet_w=None):
        rng = np.random.default_rng(seed)
        self.nodes_c, self.tets = np.asarray(nodes_c, float), np.asarray(tets)
        self.tet_w = None if tet_w is None else np.asarray(tet_w, float)
        self.surf_idx, self.surf_w = surf_idx, surf_w
        sel = rng.choice(len(surf_idx), min(n_loss, len(surf_idx)), replace=False)
        self.loss_idx, self.loss_w = surf_idx[sel], surf_w[sel]
        self.c2w, self.K = np.asarray(c2w, float), np.asarray(K, float)
        self.w2c = np.linalg.inv(self.c2w)
        self.z_ground, self.fps, self.gravity, self.contact = float(z_ground), fps, tuple(gravity), dict(contact)
        ext = self.nodes_c.max(0) - self.nodes_c.min(0)
        self.L = float(np.linalg.norm(ext))
        self.lo, self.hi = self.nodes_c.min(0) - 0.1 * ext, self.nodes_c.max(0) + 0.1 * ext
        self._W, self._sims, self._losses = {}, {}, {}

    # ---------- 几何 ----------
    def W(self, n):
        if n not in self._W:
            self._W[n] = FE.bernstein_W(self.nodes_c, self.lo, self.hi, n)
        return self._W[n]

    def rest_c(self, s, D, n):
        return s * (self.nodes_c + self.W(n) @ np.asarray(D))

    def to_world(self, Xc):
        return Xc @ self.c2w[:3, :3].T + self.c2w[:3, 3]

    def surface(self, nodes):
        return np.einsum("pk,pkd->pd", self.surf_w, np.asarray(nodes)[self.surf_idx])

    def frame_surface(self, x):
        """rollout 返回的一帧 → 这一帧的表面点（FEM：节点位置 → 嵌入的表面点；MPM 版直接就是表面点）。"""
        return self.surface(x)

    def feasible_scale(self, s, D, n):
        """原代码 feasible_scene_scale：不让任何表面点在第 0 帧落到地面以下的最大尺度（没有约束时返回 None）。"""
        Pw = self.to_world(self.surface(self.rest_c(s, D, n)))
        t = self.c2w[:3, 3]
        b = self.z_ground - t[2]            # n·(p - t)，n = +z
        if b > 0:
            return None
        d = Pw[:, 2] - t[2]                 # = s·a_i
        below = d < -1e-8
        if not below.any():
            return None
        upper = s * float((b / d[below]).min())
        return upper if upper > 0 else None

    def n_sub_for(self, s, D, n, E, nu, cfl=0.35):
        """按 CFL 选子步数：dt ≤ cfl·h_min/c_p。"""
        X = self.rest_c(s, D, n)
        t = self.tets
        a, b, c, d = X[t[:, 0]], X[t[:, 1]], X[t[:, 2]], X[t[:, 3]]
        vol = np.abs(np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)) / 6.0
        area = lambda p, q, r: 0.5 * np.linalg.norm(np.cross(q - p, r - p), axis=1)
        amax = np.max(np.stack([area(a, b, c), area(a, b, d), area(a, c, d), area(b, c, d)]), 0)
        h = float(np.percentile(3.0 * vol / amax, 1))      # 取 1% 分位，免得个别退化单元把步长拖死
        mu_l, lam_l = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
        cp = np.sqrt((lam_l + 5.0 / 6.0 * mu_l + 2 * 4.0 / 3.0 * mu_l) / self.contact["rho"])
        need = (1.0 / self.fps) / (cfl * h / cp)
        return next((v for v in N_SUB_LEVELS if v >= need), N_SUB_LEVELS[-1])

    # ---------- 仿真 ----------
    def sim(self, n_frames, n_sub):
        key = (n_frames, n_sub)
        if key not in self._sims:
            f = build_sim(self.tets, self.loss_idx, self.loss_w, self.z_ground, n_frames, n_sub, self.fps, self.gravity, self.contact, self.tet_w)
            self._sims[key] = (f, jax.jit(f))
        return self._sims[key]

    def rollout(self, s, D, n, E, nu, v0, n_frames, n_sub=None):
        """正向仿真（numpy 出）；发散就把子步数加倍重试（原代码的 dt-halving）。返回 (节点轨迹, 子步数)。"""
        n_sub = n_sub or self.n_sub_for(s, D, n, E, nu)
        Xw = jnp.asarray(self.to_world(self.rest_c(s, D, n)))
        while True:
            xs, _ = self.sim(n_frames, n_sub)[1](Xw, float(E), float(nu), jnp.asarray(np.asarray(v0, float) * s))
            xs = np.asarray(xs)
            if np.isfinite(xs).all() or n_sub >= N_SUB_LEVELS[-1]:
                return xs, n_sub
            n_sub = next(v for v in N_SUB_LEVELS if v > n_sub)

    # ---------- 损失 ----------
    def loss_fn(self, n, obs, n_sub, lam_s=0.0005, lam_m=0.0001):
        """f(s, D, log10E, x_nu, v0, wf) → ((loss, (data, 每帧损失, 每帧最低高度)), 梯度)。"""
        n_frames = int(obs["dt"].shape[0])
        w_flow = float(obs.get("w_flow", 0.0)) if "flow" in obs else 0.0       # obs 里有光流观测就加上光流项
        key = (n, n_frames, n_sub, w_flow)
        if key in self._losses:
            return self._losses[key]
        X0, Wn = jnp.asarray(self.nodes_c), jnp.asarray(self.W(n))
        R, t = jnp.asarray(self.c2w[:3, :3]), jnp.asarray(self.c2w[:3, 3])
        Rv, tv = jnp.asarray(self.w2c[:3, :3]), jnp.asarray(self.w2c[:3, 3])
        K = self.K
        lidx, lw = jnp.asarray(self.loss_idx), jnp.asarray(self.loss_w)
        Eg = jnp.asarray(FE.lattice_edges(n))
        cs = lam_s * (n - 1) ** 2 / (len(Eg) * self.L ** 2)
        cm = lam_m / (n ** 3 * self.L ** 2)
        sim = self.sim(n_frames, n_sub)[0]
        lo_nu, r_nu = ORIG["nu_bound"][0], ORIG["nu_bound"][1] - ORIG["nu_bound"][0]

        def f(s, D, l10E, xnu, v0, wf):
            Xw = (s * (X0 + Wn @ D)) @ R.T + t
            nu = 0.5 * r_nu * jnp.tanh(2.0 / r_nu * xnu) + lo_nu + 0.5 * r_nu
            xs, hmin = sim(Xw, 10.0 ** l10E, nu, v0 * lax.stop_gradient(s))
            sp = jnp.einsum("pk,tpkd->tpd", lw, xs[:, lidx])
            pc = sp @ Rv.T + tv
            uv = jnp.stack([K[0, 0] * pc[..., 0] / pc[..., 2] + K[0, 2], K[1, 1] * pc[..., 1] / pc[..., 2] + K[1, 2]], -1)
            data, per = FE.silhouette_loss(uv, obs, wf)
            if w_flow > 0:
                data = data + w_flow * FE.flow_loss(uv, pc[..., 2], obs, wf)[0]
            dE = D[Eg[:, 0]] - D[Eg[:, 1]]
            return data + cs * jnp.sum(dE * dE) + cm * jnp.sum(D * D), (data, per, hmin)

        self._losses[key] = jax.jit(jax.value_and_grad(f, argnums=(0, 1, 2, 3, 4), has_aux=True))
        return self._losses[key]


class Adam:
    def __init__(self, shape, betas=ORIG["betas"]):
        self.m, self.v, self.t, self.b1, self.b2 = np.zeros(shape), np.zeros(shape), 0, betas[0], betas[1]

    def step(self, g, lr):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        return lr * (self.m / (1 - self.b1 ** self.t)) / (np.sqrt(self.v / (1 - self.b2 ** self.t)) + 1e-12)

    def reset(self):
        self.m, self.v, self.t = np.zeros_like(self.m), np.zeros_like(self.v), 0


def fit_joint(prob, obs, opt_geom="ffd", lattice=4, n_iters=ORIG["n_iters"], n_init_frames=ORIG["n_init_frames"], full_rollout_at=ORIG["full_rollout_at"],
              lr_D=0.003, ffd_fine_at=100, opt_phys=True, opt_vel=True, init=None, log=None, max_minutes=None, log10E_range=(3.0, 7.0)):
    """几何 + 物理一起优化。opt_geom: 'none'（几何不动）/ 'scale'（只调整体尺度）/ 'ffd'（尺度 + FFD）。
    init：可选的初值 dict(s, log10E, nu, v0)。返回最终参数和逐次迭代的记录。
    max_minutes：超过这个时间就提前停（刚度估计一路变大时子步数会跟着涨，可能跑不完）；log10E_range：E 的允许范围。"""
    import time as _time
    t_start = _time.time()
    init = init or {}
    T = int(obs["dt"].shape[0])
    s = float(init.get("s", 1.0))
    l10E = float(init.get("log10E", ORIG["init_log10E"]))
    xnu = float(x_from_nu(init.get("nu", ORIG["init_nu"])))
    v0 = np.array(init.get("v0", (0.0, 0.0, 0.0)), float)
    n = 2
    D = np.zeros((8, 3))
    levels = getattr(prob, "N_SUB_LEVELS", N_SUB_LEVELS)        # 子步数的档位（FEM 和 MPM 各有一套）
    aD, a_s, aE, anu, av = Adam(D.shape), Adam(()), Adam(()), Adam(()), Adam((3,))
    hist = []
    stopped = None
    for i in range(n_iters):
        if max_minutes is not None and (_time.time() - t_start) > 60.0 * max_minutes:
            stopped = i
            if log:
                log(f"  超过 {max_minutes} 分钟，在第 {i} 次迭代提前停")
            break
        if opt_geom == "ffd" and n != lattice and i >= ffd_fine_at:      # 由粗到细：2³ → n³（Bernstein 升阶，位移场不变）
            D, n = FE.elevate(D, n, lattice), lattice
            aD = Adam(D.shape)
        max_f = int(round(n_init_frames + (T - n_init_frames) * min(1.0, (i + 1) / full_rollout_at)))
        wf = jnp.asarray((np.arange(T) < max_f).astype(float))
        E, nu = 10.0 ** l10E, float(nu_from_x(xnu))
        n_sub = prob.n_sub_for(s, D, n, E, nu)
        ok = False
        while True:
            (val, (data, per, hmin)), g = prob.loss_fn(n, obs, n_sub)(s, jnp.asarray(D), l10E, xnu, jnp.asarray(v0), wf)
            gs, gD, gE, gnu, gv = float(g[0]), np.asarray(g[1]), float(g[2]), float(g[3]), np.asarray(g[4])
            ok = bool(np.isfinite(float(val)) and np.isfinite([gs, gE, gnu]).all() and np.isfinite(gD).all() and np.isfinite(gv).all())
            if ok or n_sub >= levels[-1]:
                break
            n_sub = next(v for v in levels if v > n_sub)
            if log:
                log(f"  it {i+1}: 发散，子步数加到 {n_sub} 重试")
        hmin = np.asarray(hmin)
        hit = np.nonzero(hmin[:max_f] < 0.0)[0]
        fc = int(hit[0]) if len(hit) else None                 # 第一次碰到地面的帧
        rec = dict(it=i + 1, max_f=max_f, n_sub=n_sub, lattice=n, loss=float(data), s=s, E=E, nu=nu, v0x=v0[0], v0y=v0[1], v0z=v0[2], first_contact=-1 if fc is None else fc, ok=ok)
        hist.append(rec)
        if log and (i < 3 or (i + 1) % 10 == 0 or i == n_iters - 1):
            log(f"  it {i+1:3d} 帧 {max_f:2d} 子步 {n_sub:3d} loss {float(data):.5f}  s {s:.4f}  E {E:.3g}  nu {nu:.3f}  v0 [{v0[0]:+.2f} {v0[1]:+.2f} {v0[2]:+.2f}]  首次触地帧 {fc}")
        if not ok:                                              # 子步数到顶还发散：把材料往回拉一点再试
            l10E, xnu = max(l10E - 0.2, log10E_range[0]), 0.8 * xnu
            continue
        if opt_vel and max_f > 1:                               # 速度：一帧看不出来
            v0 = v0 - av.step(gv, ORIG["lr_vel"])
        if opt_phys and fc is not None and max_f >= fc + 2:     # 材料：碰到地面再过一帧才看得出来
            l10E = float(np.clip(l10E - float(aE.step(gE, ORIG["lr_E"])), *log10E_range))
            xnu -= float(anu.step(gnu, ORIG["lr_nu"]))
        if opt_geom == "ffd":
            D = D - aD.step(gD, lr_D * prob.L)
        if opt_geom in ("scale", "ffd") and (max_f >= 3 or fc is not None):   # 尺度：轨迹弯了或者碰地之后才有约束
            s = abs(s - float(a_s.step(gs, ORIG["lr_scale"])))
        if opt_geom in ("scale", "ffd"):                        # 第 0 帧不许穿地；夹住之后清动量
            smax = prob.feasible_scale(s, D, n)
            if smax is not None and s > smax:
                s = smax
                a_s.reset()
    return dict(s=s, D=D, n=n, log10E=l10E, E=10.0 ** l10E, nu=float(nu_from_x(xnu)), v0=v0, hist=hist, stopped_at=stopped)
