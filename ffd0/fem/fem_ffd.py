#!/usr/bin/env python3
"""可微 FEM + FFD：用单视角掩码视频（下落、着地、回弹）的梯度校正几何。

和 ffd_geometry_correction.py 的区别：那里只用第 0 帧的静态轮廓；这里把几何接到一个可微的
有限元仿真上，用整段视频的轮廓损失对几何参数求梯度。全程是四面体网格，不用粒子，不用 MPM。

    几何参数  θ = (尺度 s, FFD 控制点偏移 ΔC)
    静止形状  X(θ) = R_ref · ( s · (x + W(x)·ΔC) ) + t_ref        （和静态版同一个公式，作用在网格节点上）
    仿真      四面体 + 稳定 Neo-Hookean（Smith et al. 2018）+ 显式（辛欧拉）积分 + 地面罚函数接触
    观测      一个相机的掩码序列；损失 = 包含项 + 覆盖项（和静态版相同），对所有帧求和
    梯度      JAX 反向模式，穿过整段仿真

网格是“粗网格 + 嵌入表面”：物体体素化成四面体（每个体素 6 个），细的表面点用重心坐标嵌在里面跟着动。
依赖：numpy, scipy, jax。
"""
from itertools import permutations
from math import comb

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.ndimage import map_coordinates as jmap

jax.config.update("jax_enable_x64", True)

PAD = 96  # 画面外一圈视为“未知”，点落在那里不算违反轮廓（和静态版一致）


# ----------------------------------------------------------------------------- 网格
def voxel_tet_mesh(P, h, close=1, min_cells=8, fill=True, sub=1, w_min=0.1):
    """点云 P（表面点或体内点都行）→ 体素占据 → 四面体网格。返回 dict(nodes, tets, tet_w, lo, h, occ, nid, occ_fine, sub)。
    fill=False：不填内部空洞（P 是实心物体的体内粒子时用，免得把真实的空腔填上）。
    sub>1：先在 h/sub 的细格子上判占据，粗体素的“填充率”= 被占的细格子比例；tet_w 是每个四面体的填充率，
           仿真时质量和刚度都乘它（细长的零件不会被粗体素算成实心大块）。"""
    hf = h / sub
    lo = P.min(0) - 2.0 * h
    ijk = np.floor((P - lo) / hf).astype(int)
    shape = ijk.max(0) // sub + 3
    occf = np.zeros(shape * sub, bool)
    occf[tuple(ijk.T)] = True
    blocks = lambda o: o.reshape(shape[0], sub, shape[1], sub, shape[2], sub)
    st = np.ones((3, 3, 3), bool)
    if fill:   # 表面点云：先在粗格子上闭运算 + 填洞得到“实心”，细格子只用来算边界体素的填充率
        occ = blocks(occf).any((1, 3, 5))
        if close:
            occ = ndi.binary_closing(occ, structure=st, iterations=close)
        occ = ndi.binary_fill_holes(occ)
        fine = ndi.binary_fill_holes(ndi.binary_closing(occf, structure=st, iterations=close) if close else occf)
        interior = ndi.binary_erosion(occ)
        fine = fine | np.repeat(np.repeat(np.repeat(interior, sub, 0), sub, 1), sub, 2)
        frac = blocks(fine).mean((1, 3, 5)) * occ
    else:      # 体内粒子：占据直接由粒子决定
        if close:
            occf = ndi.binary_closing(occf, structure=st, iterations=close)
        frac = blocks(occf).mean((1, 3, 5))
        occ = frac > 0
        fine = occf
    lab, nl = ndi.label(occ)
    if nl > 1:  # 去掉零碎的小块
        sizes = ndi.sum(occ, lab, range(1, nl + 1))
        occ = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s >= min_cells])
    cells = np.argwhere(occ)
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    uniq = np.unique((cells[:, None, :] + corners[None]).reshape(-1, 3), axis=0)
    nid = -np.ones(np.array(shape) + 1, int)
    nid[tuple(uniq.T)] = np.arange(len(uniq))
    e = np.eye(3, dtype=int)
    tets = []
    for perm in permutations(range(3)):  # Kuhn 剖分：沿体对角线的 6 个四面体，相邻体素的面自动对齐
        v0 = cells
        v1 = v0 + e[perm[0]]
        v2 = v1 + e[perm[1]]
        v3 = v0 + 1
        t = np.stack([nid[tuple(v.T)] for v in (v0, v1, v2, v3)], 1)
        if np.linalg.det(np.stack([e[perm[0]], e[perm[0]] + e[perm[1]], np.ones(3)], 1)) < 0:
            t = t[:, [0, 1, 3, 2]]
        tets.append(t)
    tet_w = np.tile(np.maximum(frac[tuple(cells.T)], w_min), 6)
    occ_fine = fine & np.repeat(np.repeat(np.repeat(occ, sub, 0), sub, 1), sub, 2)       # 细格子上的实心占据（MPM 版用它撒粒子）
    return dict(nodes=lo + h * uniq, tets=np.concatenate(tets), tet_w=tet_w, lo=lo, h=h, occ=occ, nid=nid, occ_fine=occ_fine, sub=sub)


def embed(Q, mesh):
    """点 Q 在网格里的重心坐标：返回 (idx (N,4) 节点号, w (N,4) 权重)，Q ≈ Σ w·nodes[idx]。"""
    lo, h, occ, nid = mesh["lo"], mesh["h"], mesh["occ"], mesh["nid"]
    g = (Q - lo) / h
    c = np.clip(np.floor(g).astype(int), 0, np.array(occ.shape) - 1)
    bad = ~occ[tuple(c.T)]
    if bad.any():  # 落在网格外的点（被闭运算/去碎块丢掉的地方）吸附到最近的体素
        cells = np.argwhere(occ)
        c[bad] = cells[cKDTree(cells + 0.5).query(g[bad])[1]]
    u = np.clip(g - c, 0.0, 1.0)
    order = np.argsort(-u, axis=1)
    us = np.take_along_axis(u, order, 1)
    w = np.stack([1 - us[:, 0], us[:, 0] - us[:, 1], us[:, 1] - us[:, 2], us[:, 2]], 1)
    e = np.eye(3, dtype=int)
    v0 = c
    v1 = v0 + e[order[:, 0]]
    v2 = v1 + e[order[:, 1]]
    v3 = c + 1
    idx = np.stack([nid[tuple(v.T)] for v in (v0, v1, v2, v3)], 1)
    return idx, w


def surface_idx(P, k=24, thr=0.22):
    """表面点：邻域质心明显偏离自身的点（和静态版的指标用同一个判据）。"""
    d, nn = cKDTree(P).query(P, k=k + 1)
    return np.nonzero(np.linalg.norm(P - P[nn[:, 1:]].mean(1), axis=1) / d[:, -1] > thr)[0]


# ----------------------------------------------------------------------------- FFD
def bernstein_W(X, lo, hi, n):
    U = np.clip((X - lo) / (hi - lo), 0, 1)
    B = [np.stack([comb(n - 1, i) * U[:, a] ** i * (1 - U[:, a]) ** (n - 1 - i) for i in range(n)], 1) for a in range(3)]
    return np.einsum("ni,nj,nk->nijk", B[0], B[1], B[2]).reshape(len(X), n ** 3)


def lattice_edges(n):
    idx = np.arange(n ** 3).reshape(n, n, n)
    return np.concatenate([np.stack([np.take(idx, range(n - 1), axis=a).ravel(), np.take(idx, range(1, n), axis=a).ravel()], 1) for a in range(3)])


def elevate(D, n0, n1):
    """Bernstein 升阶：n0³ 格点精确换成 n1³ 格点（位移场不变）。"""
    T = np.eye(n0)
    for p in range(n0 - 1, n1 - 1):
        E = np.zeros((p + 2, p + 1))
        for i in range(p + 2):
            if i > 0:
                E[i, i - 1] = i / (p + 1)
            if i < p + 1:
                E[i, i] = 1 - i / (p + 1)
        T = E @ T
    return np.einsum("ai,bj,ck,ijkd->abcd", T, T, T, D.reshape(n0, n0, n0, 3)).reshape(n1 ** 3, 3)


# ----------------------------------------------------------------------------- 可微 FEM
DEFAULT_PHYS = dict(E=3.0e5, nu=0.3, rho=1000.0, tau_damp=1.0e-3, omega_c=400.0, zeta_c=0.1, mu_f=0.4, eps_v=0.05, g=9.8,
                    fps=30.0, n_sub=80, n_frames=24)


def build_sim(tets, cidx, cw, phys, z_ground):
    """返回 simulate(Xw, E) → 每帧的节点位置 (T+1, n, 3)。Xw：世界坐标下的静止形状，t=0 时静止释放。
    cidx/cw：接触点（嵌入的表面点）的节点号和重心权重。地面是 z = z_ground，重力沿 -z。"""
    tets = jnp.asarray(tets)
    cidx = jnp.asarray(cidx)
    cw = jnp.asarray(cw)
    nu, rho = phys["nu"], phys["rho"]
    dt = 1.0 / phys["fps"] / phys["n_sub"]
    kc, cn = phys["omega_c"] ** 2, 2 * phys["zeta_c"] * phys["omega_c"]
    gvec = jnp.array([0.0, 0.0, -phys["g"]])
    n_pts = cidx.shape[0]

    def edges(x):
        x0 = x[tets[:, 0]]
        return jnp.stack([x[tets[:, 1]] - x0, x[tets[:, 2]] - x0, x[tets[:, 3]] - x0], -1)

    def energy(x, Dm_inv, vol, mu, lam):  # 稳定 Neo-Hookean，单元翻转也不会出 NaN
        Fm = edges(x) @ Dm_inv
        Ic = jnp.sum(Fm * Fm, (1, 2))
        J = jnp.linalg.det(Fm)
        alpha = 1.0 + mu / lam - mu / (4.0 * lam)
        return jnp.sum(vol * (0.5 * mu * (Ic - 3.0) - 0.5 * mu * jnp.log(Ic + 1.0) + 0.5 * lam * (J - alpha) ** 2))

    def dissipation(v, x, Dm_inv, vol, eta):  # 应变率阻尼（对刚体运动不起作用）
        Fm = edges(x) @ Dm_inv
        Fd = edges(v) @ Dm_inv
        Ed = 0.5 * (jnp.swapaxes(Fm, 1, 2) @ Fd + jnp.swapaxes(Fd, 1, 2) @ Fm)
        return 0.5 * eta * jnp.sum(vol * jnp.sum(Ed * Ed, (1, 2)))

    g_el = jax.grad(energy)
    g_ds = jax.grad(dissipation)

    def contact(x, v, mp):
        xp = jnp.einsum("pk,pkd->pd", cw, x[cidx])
        vp = jnp.einsum("pk,pkd->pd", cw, v[cidx])
        pen = jnp.maximum(z_ground - xp[:, 2], 0.0)
        fn = kc * mp * pen
        act = pen / (pen + 1e-3)
        vt = vp[:, :2]
        ft = -phys["mu_f"] * fn[:, None] * vt / jnp.sqrt(jnp.sum(vt * vt, 1, keepdims=True) + phys["eps_v"] ** 2)
        fp = jnp.concatenate([ft, (fn - cn * mp * act * vp[:, 2])[:, None]], 1)
        return jnp.zeros_like(x).at[cidx].add(cw[:, :, None] * fp[:, None, :])

    def simulate(Xw, E):
        Dm = edges(Xw)
        vol = jnp.abs(jnp.linalg.det(Dm)) / 6.0
        Dm_inv = jnp.linalg.inv(Dm)
        mass = jnp.zeros(Xw.shape[0]).at[tets].add(rho * vol[:, None] / 4.0)
        mu_l, lam_l = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
        mu, lam = 4.0 / 3.0 * mu_l, lam_l + 5.0 / 6.0 * mu_l
        eta = E * phys["tau_damp"]
        mp = jnp.sum(mass) / n_pts

        def sub(state, _):
            x, v = state
            f = -g_el(x, Dm_inv, vol, mu, lam) - g_ds(v, x, Dm_inv, vol, eta) + contact(x, v, mp)
            v = v + dt * (f / mass[:, None] + gvec)
            return (x + dt * v, v), None

        def frame(state, _):
            state, _ = lax.scan(sub, state, None, length=phys["n_sub"])
            return state, state[0]

        _, xs = lax.scan(frame, (Xw, jnp.zeros_like(Xw)), None, length=phys["n_frames"])
        return jnp.concatenate([Xw[None], xs], 0)

    return simulate


# ----------------------------------------------------------------------------- 相机、掩码、损失
def project_np(Xw, K, w2c):
    Xc = Xw @ w2c[:3, :3].T + w2c[:3, 3]
    return np.stack([K[0, 0] * Xc[..., 0] / Xc[..., 2] + K[0, 2], K[1, 1] * Xc[..., 1] / Xc[..., 2] + K[1, 2]], -1)


def render_mask(uv, shape, r=4):
    """密集表面点的投影 → 掩码（闭运算 + 填洞）。"""
    H, W = shape
    occ = np.zeros((H, W), bool)
    ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    occ[vi[ok], ui[ok]] = True
    st = ndi.generate_binary_structure(2, 1)
    m = ndi.binary_dilation(occ, st, iterations=r)
    m = ndi.binary_fill_holes(m)
    return ndi.binary_erosion(np.pad(m, r), st, iterations=r)[r:-r, r:-r]


def make_obs(masks, rng, n_q=250):
    """掩码序列 → 损失要用的常量：到掩码的距离变换（外扩 PAD）、掩码内采样点、面积。"""
    dts, qs, s2 = [], [], []
    for m in masks:
        dts.append(ndi.distance_transform_edt(~np.pad(m, PAD, constant_values=True)))
        ys, xs = np.nonzero(m)
        sel = rng.choice(len(xs), n_q, replace=len(xs) < n_q)
        qs.append(np.stack([xs[sel], ys[sel]], 1).astype(float))
        s2.append(float(m.sum()))
    return dict(dt=jnp.asarray(np.stack(dts)), q=jnp.asarray(np.stack(qs)), s2=jnp.asarray(np.array(s2)), shape=masks[0].shape)


def estimate_flow(images, masks, fb_tol=1.5):
    """相邻帧的光流（第 t−1 帧 → 第 t 帧），用 OpenCV 的 DIS 估。images：灰度图序列（uint8）；masks：对应的掩码。
    返回 (flow (T,H,W,2)，valid (T,H,W))：flow[t] 定义在第 t−1 帧的像素上（flow[0] 全 0）；
    valid[t] = 在第 t−1 帧的掩码里（往里缩 2 像素），而且前向、后向光流互相对得上（差 < fb_tol 像素）。"""
    import cv2
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    T, (H, W) = len(images), images[0].shape
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    flow, valid = np.zeros((T, H, W, 2), np.float32), np.zeros((T, H, W), np.float32)
    for t in range(1, T):
        f = dis.calc(images[t - 1], images[t], None)
        b = dis.calc(images[t], images[t - 1], None)
        bw = np.stack([cv2.remap(b[..., d], gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR) for d in range(2)], -1)
        inside = ndi.binary_erosion(masks[t - 1], iterations=2)
        flow[t], valid[t] = f, (inside & (np.linalg.norm(f + bw, axis=-1) < fb_tol)).astype(np.float32)
    return flow, valid


def oracle_flow(surf_frames, K, w2c, masks, cell=4, tol=0.03):
    """“完全准”的光流（上限对照用）：由真值表面点的轨迹直接算。surf_frames：每帧同一批表面点（世界坐标）。
    每帧取朝相机这一面的点（粗的深度缓冲），它们的像素位移用最近邻铺满掩码。返回格式同 estimate_flow。"""
    T, (H, W) = len(surf_frames), masks[0].shape
    proj = []
    for S in surf_frames:
        Xc = S @ w2c[:3, :3].T + w2c[:3, 3]
        proj.append((np.stack([K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2], K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]], 1), Xc[:, 2]))
    flow, valid = np.zeros((T, H, W, 2), np.float32), np.zeros((T, H, W), np.float32)
    for t in range(1, T):
        (uva, za), (uvb, _) = proj[t - 1], proj[t]
        c = np.floor(uva / cell).astype(int)
        ok = (c[:, 0] >= 0) & (c[:, 1] >= 0) & (c[:, 0] < W // cell) & (c[:, 1] < H // cell)
        zb = np.full((H // cell, W // cell), np.inf)
        np.minimum.at(zb, (c[ok, 1], c[ok, 0]), za[ok])
        vis = ok.copy()
        vis[ok] = za[ok] <= zb[c[ok, 1], c[ok, 0]] * (1 + tol)
        ys, xs = np.nonzero(masks[t - 1])
        if vis.sum() < 10 or len(xs) == 0:
            continue
        nn = cKDTree(uva[vis]).query(np.stack([xs, ys], 1).astype(float))[1]
        flow[t][ys, xs] = (uvb - uva)[vis][nn]
        valid[t] = masks[t - 1]
    return flow, valid


def add_flow(obs, flow, valid, w_flow=1.0):
    """把光流观测放进 obs（make_obs 的输出）。之后的损失函数看到 obs 里有 "flow" 就会加上 w_flow × 光流项。"""
    obs = dict(obs)
    obs["flow"], obs["fvalid"], obs["w_flow"] = jnp.asarray(np.asarray(flow, float)), jnp.asarray(np.asarray(valid, float)), float(w_flow)
    return obs


def flow_loss(uv, z, obs, wf, cell=8, tol=0.03, delta=3.0):
    """光流损失（相邻帧）。uv (T,P,2)、z (T,P)：表面点投影到参考相机的像素和深度。
    对每个 t ≥ 1：点在两帧之间的像素位移 uv[t] − uv[t−1]，和观测光流在 uv[t−1] 处的值比（Huber，3 像素以外按线性算）。
    只算第 t−1 帧里朝相机这一面的点（粗的深度缓冲，不参与求导），并乘上观测光流在那里的可信度。
    和轮廓损失一样除以掩码面积，所以两项的量纲相同。返回 (加权平均, 每帧的值)。"""
    flow, fvalid = obs["flow"], obs["fvalid"]
    H, W = flow.shape[1], flow.shape[2]
    Hc, Wc = H // cell, W // cell

    def one(uv_a, z_a, uv_b, f_t, v_t, s2_a):
        cx = jnp.clip(jnp.floor(uv_a[:, 0] / cell).astype(int), 0, Wc - 1)
        cy = jnp.clip(jnp.floor(uv_a[:, 1] / cell).astype(int), 0, Hc - 1)
        zb = jnp.full((Hc, Wc), jnp.inf).at[cy, cx].min(z_a)
        coords = [uv_a[:, 1], uv_a[:, 0]]
        w = (z_a <= zb[cy, cx] * (1.0 + tol)) * jmap(v_t, coords, order=1, mode="constant", cval=0.0)
        tgt = jnp.stack([jmap(f_t[..., 0], coords, order=1, mode="nearest"), jmap(f_t[..., 1], coords, order=1, mode="nearest")], 1)
        w, tgt = jax.lax.stop_gradient(w), jax.lax.stop_gradient(tgt)
        e = jnp.sqrt(jnp.sum((uv_b - uv_a - tgt) ** 2, 1) + 1e-12)
        hub = jnp.where(e < delta, e * e, 2.0 * delta * e - delta * delta)
        return jnp.sum(w * hub) / (jnp.sum(w) + 1e-6) / s2_a

    per = jax.vmap(one)(uv[:-1], z[:-1], uv[1:], flow[1:], fvalid[1:], obs["s2"][:-1])
    per = jnp.concatenate([jnp.zeros(1), per])
    return jnp.sum(wf[1:] * per[1:]) / jnp.maximum(jnp.sum(wf[1:]), 1.0), per


def silhouette_loss(uv, obs, wf, tau=2.5):
    """uv (T+1, P, 2)；每帧：包含项（点不能落到掩码外）+ 覆盖项（掩码采样点 tau 像素内要有点）。wf：每帧的权重。"""
    def one(uv_k, dt_k, q_k, s2_k):
        d = jmap(dt_k, [uv_k[:, 1] + PAD, uv_k[:, 0] + PAD], order=1, mode="nearest")
        cont = jnp.mean(d * d)
        d2 = jnp.sum(q_k * q_k, 1)[:, None] + jnp.sum(uv_k * uv_k, 1)[None, :] - 2.0 * q_k @ uv_k.T
        dmin = jnp.sqrt(jnp.maximum(jnp.min(d2, 1), 0.0) + 1e-9)
        cov = jnp.mean(jnp.maximum(dmin - tau, 0.0) ** 2)
        return (cont + cov) / s2_k
    per = jax.vmap(one)(uv, obs["dt"], obs["q"], obs["s2"])
    return jnp.sum(wf * per) / jnp.sum(wf), per


# ----------------------------------------------------------------------------- 一个“待校正的几何”
class Problem:
    """把网格、FFD、仿真、相机、观测装在一起。所有 *_c 量在参考相机坐标系，*_w 在世界坐标系。"""

    def __init__(self, nodes_c, tets, surf_idx, surf_w, c2w, K, z_ground, phys, n_loss=1500, seed=0):
        rng = np.random.default_rng(seed)
        self.nodes_c, self.tets = np.asarray(nodes_c, float), np.asarray(tets)
        self.surf_idx, self.surf_w = surf_idx, surf_w          # 全部嵌入表面点（算指标、画图）
        sel = rng.choice(len(surf_idx), min(n_loss, len(surf_idx)), replace=False)
        self.loss_idx, self.loss_w = surf_idx[sel], surf_w[sel]  # 子集：算损失和接触
        self.c2w, self.K, self.z_ground, self.phys = np.asarray(c2w, float), np.asarray(K, float), float(z_ground), dict(phys)
        self.w2c = np.linalg.inv(self.c2w)
        ext = self.nodes_c.max(0) - self.nodes_c.min(0)
        self.L = float(np.linalg.norm(ext))
        self.lo, self.hi = self.nodes_c.min(0) - 0.1 * ext, self.nodes_c.max(0) + 0.1 * ext
        self.sim = build_sim(self.tets, self.loss_idx, self.loss_w, self.phys, self.z_ground)
        self._sim_jit = jax.jit(self.sim)
        self._cache = {}

    # --- 几何 ---
    def W(self, n):
        if n not in self._cache:
            self._cache[n] = bernstein_W(self.nodes_c, self.lo, self.hi, n)
        return self._cache[n]

    def rest_nodes_c(self, ls, D, n):
        return np.exp(ls) * (self.nodes_c + self.W(n) @ np.asarray(D))

    def to_world(self, Xc):
        return Xc @ self.c2w[:3, :3].T + self.c2w[:3, 3]

    def surface(self, nodes):
        return np.einsum("pk,pkd->pd", self.surf_w, np.asarray(nodes)[self.surf_idx])

    # --- 正向仿真（numpy 进，numpy 出）---
    def forward(self, ls=0.0, D=None, n=2, E=None):
        D = np.zeros((n ** 3, 3)) if D is None else D
        Xw = self.to_world(self.rest_nodes_c(ls, D, n))
        return np.asarray(self._sim_jit(jnp.asarray(Xw), self.phys["E"] if E is None else E))

    def render(self, xs, shape, r=4):
        return [render_mask(project_np(self.surface(x), self.K, self.w2c), shape, r) for x in xs]

    # --- 损失 ---
    def make_loss(self, n, obs, lam_s=0.0005, lam_m=0.0001, dynamic=True, grad=True):
        """返回 jit 好的 f(ls, D, lE, wf) → ((loss, aux), (grad_ls, grad_D, grad_lE))。dynamic=False：只用第 0 帧（不仿真）。
        grad=False：只算损失（粗搜尺度时用）。"""
        X0, Wn = jnp.asarray(self.nodes_c), jnp.asarray(self.W(n))
        R, t = jnp.asarray(self.c2w[:3, :3]), jnp.asarray(self.c2w[:3, 3])
        Rv, tv = jnp.asarray(self.w2c[:3, :3]), jnp.asarray(self.w2c[:3, 3])
        K = self.K
        lidx, lw = jnp.asarray(self.loss_idx), jnp.asarray(self.loss_w)
        Eg = jnp.asarray(lattice_edges(n))
        cs = lam_s * (n - 1) ** 2 / (len(Eg) * self.L ** 2)
        cm = lam_m / (n ** 3 * self.L ** 2)
        sim = self.sim

        def f(ls, D, lE, wf):
            Xw = (jnp.exp(ls) * (X0 + Wn @ D)) @ R.T + t
            xs = sim(Xw, jnp.exp(lE)) if dynamic else Xw[None]
            sp = jnp.einsum("pk,tpkd->tpd", lw, xs[:, lidx])
            pc = sp @ Rv.T + tv
            uv = jnp.stack([K[0, 0] * pc[..., 0] / pc[..., 2] + K[0, 2], K[1, 1] * pc[..., 1] / pc[..., 2] + K[1, 2]], -1)
            o = obs if dynamic else dict(dt=obs["dt"][:1], q=obs["q"][:1], s2=obs["s2"][:1])
            data, per = silhouette_loss(uv, o, wf if dynamic else wf[:1])
            dE = D[Eg[:, 0]] - D[Eg[:, 1]]
            return data + cs * jnp.sum(dE * dE) + cm * jnp.sum(D * D), (data, per)

        if not grad:
            return jax.jit(f)
        return jax.jit(jax.value_and_grad(f, argnums=(0, 1, 2), has_aux=True))


# ----------------------------------------------------------------------------- 优化
class Adam:
    def __init__(self, shape):
        self.m, self.v, self.t = np.zeros(shape), np.zeros(shape), 0

    def step(self, g, lr):
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g * g
        return lr * (self.m / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.999 ** self.t)) + 1e-12)


def fit(prob, obs, stages, ls0=0.0, lE0=None, opt_E=False, opt_scale=True, lr=0.01, lr_E=0.03, dynamic=True, horizon=None, log=None, clip=10.0):
    """stages: [(类型, 格点数 n, 迭代数)]，类型 'scale'（只调尺度）或 'ffd'（尺度 + 控制点）。
    horizon: [(从第几次迭代起, 用前几帧)]，逐步加长用到的视频长度；None = 一直用全部帧。"""
    T1 = obs["dt"].shape[0]
    ls, lE = float(ls0), float(np.log(prob.phys["E"]) if lE0 is None else lE0)
    D, ncur, hist, it_all = np.zeros((8, 3)), 2, [], 0
    for kind, n, nit in stages:
        if n != ncur:
            D, ncur = elevate(D, ncur, n), n
        vg = prob.make_loss(n, obs, dynamic=dynamic)
        aD, als, aE = Adam(D.shape), Adam(()), Adam(())
        for it in range(1, nit + 1):
            it_all += 1
            nf = T1
            if horizon:
                nf = [h for s, h in horizon if it_all >= s][-1]
            wf = jnp.asarray((np.arange(T1) < nf).astype(float))
            (val, (data, per)), (gls, gD, glE) = vg(ls, jnp.asarray(D), lE, wf)
            gls, gD, glE = float(gls), np.asarray(gD), float(glE)
            if not np.isfinite(val) or not np.isfinite(gls) or not np.isfinite(gD).all():
                hist.append(dict(it=it_all, kind=kind, n=n, loss=float("nan"), s=float(np.exp(ls)), E=float(np.exp(lE)), nf=nf))
                if log:
                    log(f"  it {it_all}: 非有限值，跳过这一步")
                ls *= 0.98
                continue
            gn = float(np.sqrt(gls ** 2 + (gD ** 2).sum() * prob.L ** 2))
            sc = min(1.0, clip / (gn + 1e-12))
            a = lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * it / nit)))
            hist.append(dict(it=it_all, kind=kind, n=n, loss=float(data), s=float(np.exp(ls)), E=float(np.exp(lE)), nf=nf, gnorm=gn))
            if opt_scale:
                ls -= float(als.step(gls * sc, a))
            if kind == "ffd":
                D = D - aD.step(gD * sc, a * prob.L)
            if opt_E and dynamic:
                lE -= float(aE.step(glE * sc, lr_E * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * it / nit)))))
            if log and (it == 1 or it % 10 == 0 or it == nit):
                log(f"  it {it_all:4d} [{kind} n={n} 帧={nf}] loss {float(data):.5f}  s {np.exp(ls):.4f}  E {np.exp(lE):.3g}  |g| {gn:.3g}")
    return dict(ls=ls, s=float(np.exp(ls)), D=D, n=ncur, lE=lE, E=float(np.exp(lE)), hist=hist)


def scale_search(prob, obs, grid, wf=None, dynamic=True, log=None):
    """只改尺度，粗搜一遍（只做正向），返回损失最小的 log s。"""
    fv = prob.make_loss(2, obs, dynamic=dynamic, grad=False)
    T1 = obs["dt"].shape[0]
    wf = jnp.ones(T1) if wf is None else wf
    D0, lE = jnp.zeros((8, 3)), float(np.log(prob.phys["E"]))
    out = []
    for s in grid:
        val, (data, per) = fv(float(np.log(s)), D0, lE, wf)
        out.append(float(data) if np.isfinite(float(data)) else np.inf)
        if log:
            log(f"  s = {s:.3f}: loss {out[-1]:.5f}")
    return float(np.log(grid[int(np.argmin(out))])), out


# ----------------------------------------------------------------------------- 指标
def chamfer(A, B):
    return 0.5 * (cKDTree(B).query(A)[0].mean() + cKDTree(A).query(B)[0].mean())


def geometry_metrics(Sc, Gc, Ldiag):
    """Sc、Gc：估计和真值的表面点（参考相机坐标系）。返回 % 包围盒对角线的 Chamfer：不对齐 / 对齐整体尺度后。"""
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda q: chamfer(np.exp(q) * Sc[::2], Gc[::2]), bounds=(np.log(0.4), np.log(2.5)), method="bounded", options=dict(xatol=1e-3))
    sa = float(np.exp(r.x))
    return dict(cd_raw=100 * chamfer(Sc, Gc) / Ldiag, cd_shape=100 * chamfer(sa * Sc, Gc) / Ldiag, s_align=sa)
