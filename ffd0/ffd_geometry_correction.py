#!/usr/bin/env python3
"""FFD 几何校正（只做几何，不含物理）。

做的事：给一个有误差的物体几何（点云 / 粒子 / 网格顶点），用
    x_world = R_ref · ( s · (x + W(x)·ΔC) ) + t_ref
把它校正到和多视角掩码轮廓一致。s 是沿参考相机射线的整体尺度，
W 是 n×n×n Bernstein 格点（FFD）的权重，ΔC 是控制点偏移。
格点坐标轴和参考相机对齐（z = 视线方向）。优化顺序：先只调 s，再 2×2×2，再 n×n×n。

数据格式：MonoPhysics 数据集的一个物体目录，里面有
    camera.json, particles/<帧>.ply（真值粒子，只用来评测）, masks/<相机>_<帧>.png

用法：
  # 1) 在真值上人为加误差再校正（和图表里的实验一致）
  python ffd_geometry_correction.py --scene_dir ".../neohookean/PEEKABOO_ROLLER" --frame 17 --error_seed 7200
  # 2) 用自己的错误几何（例如 SAM 3D 的输出；世界坐标系下的点，PLY）
  python ffd_geometry_correction.py --scene_dir ".../neohookean/PEEKABOO_ROLLER" --frame 17 --init_ply my_points.ply

依赖：numpy, scipy, pillow。
"""
import argparse, glob, json, os, re
from math import comb

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt, map_coordinates
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree

PAD = 96  # 画面外一圈视为“未知”，点落在那里不算违反轮廓


# ----------------------------------------------------------------------------- 读数据
def read_ply_xyz(path):
    """读 PLY 的顶点坐标（ascii 或 binary_little_endian）。"""
    raw = open(path, "rb").read()
    i = raw.find(b"end_header")
    head = raw[:i].decode(errors="replace")
    body = raw[i + len(b"end_header\n"):]
    n = int(re.search(r"element vertex (\d+)", head).group(1))
    vert = head.split("element vertex")[1].split("element")[0]
    props = re.findall(r"property (\w+) (\w+)", vert)
    if "format ascii" in head:
        a = np.array(body.split()[: n * len(props)], dtype=np.float64).reshape(n, len(props))
        names = [p[1] for p in props]
        return np.stack([a[:, names.index(k)] for k in "xyz"], 1)
    tmap = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1", "uint8": "u1",
            "char": "i1", "int8": "i1", "short": "<i2", "ushort": "<u2", "int": "<i4", "int32": "<i4", "uint": "<u4"}
    dt = np.dtype([(nm, tmap[tp]) for tp, nm in props])
    a = np.frombuffer(body[: n * dt.itemsize], dtype=dt, count=n)
    return np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)


def load_scene(scene_dir, frame):
    cam = json.load(open(os.path.join(scene_dir, "camera.json")))
    P = read_ply_xyz(os.path.join(scene_dir, "particles", f"{frame:03d}.ply"))
    views = []
    for mp in sorted(glob.glob(os.path.join(scene_dir, "masks", f"*_{frame:03d}.png"))):
        ci = int(os.path.basename(mp).split("_")[0])
        if os.path.getsize(mp) < 100:  # 数据集里有 0 字节的掩码文件，跳过
            continue
        m = np.array(Image.open(mp))
        m = m[..., 0] if m.ndim == 3 else m
        if (m > 127).sum() < 50:  # 物体不在这台相机的画面里
            continue
        c = cam["cameras"][ci]
        w2c = np.linalg.inv(np.array(c["c2w"], float)[frame])  # opencv 约定：x 右, y 下, z 前
        views.append(dict(cam=ci, K=np.array(c["intrinsics"], float), w2c=w2c, mask=m > 127))
    return P, views


def to_cam(P, w2c):
    return P @ w2c[:3, :3].T + w2c[:3, 3]


# ----------------------------------------------------------------------------- FFD
def bernstein_W(X, lo, hi, n):
    U = np.clip((X - lo) / (hi - lo), 0, 1)
    B = [np.stack([comb(n - 1, i) * U[:, a] ** i * (1 - U[:, a]) ** (n - 1 - i) for i in range(n)], 1) for a in range(3)]
    return np.einsum("ni,nj,nk->nijk", B[0], B[1], B[2]).reshape(len(X), n ** 3)


def lattice_edges(n):
    idx = np.arange(n ** 3).reshape(n, n, n)
    e = [np.stack([np.take(idx, range(n - 1), axis=a).ravel(), np.take(idx, range(1, n), axis=a).ravel()], 1) for a in range(3)]
    return np.concatenate(e)


def elevate(D, n0, n1):
    """Bernstein 升阶：把 n0^3 格点精确换成 n1^3 格点（位移场不变）。"""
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


def apply_ffd(Xc0, fit):
    """对参考相机坐标系下的点施加 尺度 + FFD。"""
    out = np.empty_like(Xc0)
    for i in range(0, len(Xc0), 20000):
        blk = Xc0[i:i + 20000]
        out[i:i + 20000] = fit["s"] * (blk + bernstein_W(blk, fit["lo"], fit["hi"], fit["n"]) @ fit["D"])
    return out


# ----------------------------------------------------------------------------- 轮廓损失
class View:
    """一个相机的掩码监督。点坐标都在参考相机坐标系里。"""

    def __init__(self, v, ref_c2w, rng, n_cov=1500):
        self.K = v["K"]
        A = v["w2c"] @ ref_c2w
        self.R, self.t = A[:3, :3], A[:3, 3]
        m = v["mask"]
        self.S = np.sqrt(m.sum())
        self.shape = m.shape
        allowed = np.pad(m, PAD, constant_values=True)
        self.d = distance_transform_edt(~allowed)
        self.gy, self.gx = np.gradient(self.d)
        ys, xs = np.nonzero(m)
        sel = rng.choice(len(xs), min(n_cov, len(xs)), replace=False)
        self.msamp = np.stack([xs[sel], ys[sel]], 1).astype(float)

    def project(self, Z):
        Xv = Z @ self.R.T + self.t
        uv = np.stack([self.K[0, 0] * Xv[:, 0] / Xv[:, 2] + self.K[0, 2], self.K[1, 1] * Xv[:, 1] / Xv[:, 2] + self.K[1, 2]], 1)
        return uv, Xv

    def loss_grad(self, Z, tau=2.5):
        """包含项：点的投影要落在掩码里；覆盖项：掩码里每个采样像素 tau 像素内要有点。返回 (loss, dloss/dZ)。"""
        uv, Xv = self.project(Z)
        u, v = uv[:, 0], uv[:, 1]
        x, y, z = Xv.T
        fx, fy = self.K[0, 0], self.K[1, 1]
        H, W = self.shape
        S2 = self.S ** 2
        N = len(Z)
        uc = np.clip(u + PAD, 0, W + 2 * PAD - 1)
        vc = np.clip(v + PAD, 0, H + 2 * PAD - 1)
        d = map_coordinates(self.d, [vc, uc], order=1)
        gx = map_coordinates(self.gx, [vc, uc], order=1)
        gy = map_coordinates(self.gy, [vc, uc], order=1)
        loss = (d ** 2).mean() / S2
        gu = 2 * d * gx / (N * S2)
        gv = 2 * d * gy / (N * S2)
        dist, nn = cKDTree(uv).query(self.msamp)
        h = np.maximum(dist - tau, 0)
        Kn = len(self.msamp)
        loss += (h ** 2).mean() / S2
        w = np.where(dist > 1e-9, 2 * h / (np.maximum(dist, 1e-9) * Kn * S2), 0)
        diff = (uv[nn] - self.msamp) * w[:, None]
        np.add.at(gu, nn, diff[:, 0])
        np.add.at(gv, nn, diff[:, 1])
        gX = np.stack([gu * fx / z, gv * fy / z, -(gu * fx * x + gv * fy * y) / z ** 2], 1)
        return loss, gX @ self.R


def fit_ffd(Xc0, views, n=4, iters=(60, 120, 220), lr=0.01, lam_s=0.0005, lam_m=0.0001, opt_scale=True, ffd=True, n_fit=4000, seed=0, freeze_depth=False):
    """只用轮廓拟合 整体尺度 s 和 FFD 控制点偏移 D。单视角时尺度不可观测，应传 opt_scale=False。
    freeze_depth=True：控制点只在参考相机的像平面内移动（不动深度），对应 MonoPhysics 的“只做切向细化”。"""
    rng = np.random.default_rng(seed)
    ext = Xc0.max(0) - Xc0.min(0)
    L = np.linalg.norm(ext)
    lo, hi = Xc0.min(0) - 0.1 * ext, Xc0.max(0) + 0.1 * ext
    X = Xc0[rng.choice(len(Xc0), min(n_fit, len(Xc0)), replace=False)]
    stages = ([("scale", 2, iters[0])] if opt_scale else []) + ([("ffd", 2, iters[1]), ("ffd", n, iters[2])] if ffd else [])
    D = np.zeros((8, 3))
    ls, ncur, hist = 0.0, 2, []
    for kind, ns, nit in stages:
        if ns != ncur:
            D = elevate(D, ncur, ns)
            ncur = ns
        W = bernstein_W(X, lo, hi, ns)
        E = lattice_edges(ns)
        cs = lam_s * (ns - 1) ** 2 / (len(E) * L ** 2)  # 平滑正则：相邻控制点偏移之差
        cm = lam_m / (ns ** 3 * L ** 2)                 # 幅值正则
        m1, m2 = [np.zeros_like(D), 0.0], [np.zeros_like(D), 0.0]
        for it in range(1, nit + 1):
            s = np.exp(ls)
            Z = s * (X + W @ D)
            loss, gZ = 0.0, np.zeros_like(Z)
            for vw in views:
                l, g = vw.loss_grad(Z)
                loss += l / len(views)
                gZ += g / len(views)
            dE = D[E[:, 0]] - D[E[:, 1]]
            gR = np.zeros_like(D)
            np.add.at(gR, E[:, 0], 2 * cs * dE)
            np.add.at(gR, E[:, 1], -2 * cs * dE)
            gD = W.T @ (s * gZ) + gR + 2 * cm * D
            if freeze_depth:
                gD[:, 2] = 0.0
            gls = float((gZ * Z).sum())
            hist.append(loss + cs * (dE ** 2).sum() + cm * (D ** 2).sum())
            a = lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * it / nit)))
            for k, (g, step) in enumerate([(gD, a * L), (gls, a)]):  # Adam
                m1[k] = 0.9 * m1[k] + 0.1 * g
                m2[k] = 0.999 * m2[k] + 0.001 * g * g
                upd = step * (m1[k] / (1 - 0.9 ** it)) / (np.sqrt(m2[k] / (1 - 0.999 ** it)) + 1e-12)
                if k == 0 and kind == "ffd":
                    D = D - upd
                if k == 1 and opt_scale:
                    ls = ls - upd
    return dict(D=D, s=float(np.exp(ls)), lo=lo, hi=hi, n=ncur, hist=hist)


def fit_oracle(Xc0, Gc, n=4, n_fit=20000, seed=0):
    """上限：用真值逐点对应做 FFD 最小二乘（只有人为加误差时才有这种对应）。"""
    rng = np.random.default_rng(seed)
    ext = Xc0.max(0) - Xc0.min(0)
    lo, hi = Xc0.min(0) - 0.1 * ext, Xc0.max(0) + 0.1 * ext
    sel = rng.choice(len(Xc0), min(n_fit, len(Xc0)), replace=False)
    W = bernstein_W(Xc0[sel], lo, hi, n)
    D = np.linalg.solve(W.T @ W + 1e-6 * len(sel) * np.eye(n ** 3), W.T @ (Gc[sel] - Xc0[sel]))
    return dict(D=D, s=1.0, lo=lo, hi=hi, n=n, hist=[])


# ----------------------------------------------------------------------------- 人为误差与评测
def make_error(Gc, rng, depth_stretch=(0.6, 1.6), amp_lat=0.02, amp_depth=0.08, scale=(0.8, 1.25), nwave=6):
    """在参考相机坐标系里造一个“单目重建式”的误差：深度拉伸 + 平滑扭曲 + 整体尺度。"""
    c = Gc.mean(0)
    L = np.linalg.norm(Gc.max(0) - Gc.min(0))
    X = Gc.copy()
    a = np.exp(rng.uniform(np.log(depth_stretch[0]), np.log(depth_stretch[1])))
    X[:, 2] = c[2] + a * (X[:, 2] - c[2])
    disp = np.zeros_like(X)
    for _ in range(nwave):
        w = rng.normal(size=3)
        w = w / np.linalg.norm(w) * rng.uniform(1.5, 4.5) * np.pi / L
        disp += np.sin((X - c) @ w + rng.uniform(0, 2 * np.pi))[:, None] * (rng.normal(size=3) * np.array([amp_lat, amp_lat, amp_depth]) * L / np.sqrt(nwave))
    s0 = np.exp(rng.uniform(np.log(scale[0]), np.log(scale[1])))
    return (X + disp) * s0, dict(depth_stretch=float(a), scale=float(s0))


def surface_idx(P, k=24, thr=0.22):
    """表面粒子：邻域质心明显偏离自身的点。"""
    d, nn = cKDTree(P).query(P, k=k + 1)
    shift = np.linalg.norm(P - P[nn[:, 1:]].mean(1), axis=1) / d[:, -1]
    return np.nonzero(shift > thr)[0]


def chamfer(A, B):
    return 0.5 * (cKDTree(B).query(A)[0].mean() + cKDTree(A).query(B)[0].mean())


def splat(uv, shape, r=3):
    H, W = shape
    occ = np.zeros((H, W), bool)
    ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    occ[vi[ok], ui[ok]] = True
    return binary_fill_holes(binary_dilation(occ, iterations=r))


def evaluate(Yc, Gc, surfY, surfG, hold, hold_gt, corr=False):
    """cd_shape：对齐整体尺度后的表面 Chamfer（% 包围盒对角线）；cd_raw：不对齐；iou_hold：留出相机的轮廓 IoU。"""
    L = np.linalg.norm(Gc.max(0) - Gc.min(0))
    r = minimize_scalar(lambda q: chamfer(np.exp(q) * Yc[surfY[::3]], Gc[surfG[::3]]), bounds=(np.log(0.5), np.log(2.0)), method="bounded", options=dict(xatol=1e-3))
    sa = float(np.exp(r.x))
    out = dict(cd_shape=100 * chamfer(sa * Yc[surfY], Gc[surfG]) / L, cd_raw=100 * chamfer(Yc[surfY], Gc[surfG]) / L, s_align=sa)
    ious = []
    for vw, gm in zip(hold, hold_gt):
        occ = splat(vw.project(Yc[::3])[0], vw.shape)
        ious.append((occ & gm).sum() / (occ | gm).sum())
    out["iou_hold"] = float(np.mean(ious)) if ious else float("nan")
    if corr:  # 逐点误差，只有点一一对应时才有意义
        e = sa * Yc - Gc
        out["rms_lat"] = 100 * np.sqrt((e[:, :2] ** 2).sum(1).mean()) / L
        out["rms_depth"] = 100 * np.sqrt((e[:, 2] ** 2).mean()) / L
    return out


# ----------------------------------------------------------------------------- 主程序
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", required=True)
    ap.add_argument("--frame", type=int, required=True)
    ap.add_argument("--init_ply", default=None, help="自己的错误几何（世界坐标系点云）；不给就在真值上人为加误差")
    ap.add_argument("--error_seed", type=int, default=0, help="人为误差的随机种子")
    ap.add_argument("--views", default="1,2,3,5", help="用几个视角的轮廓，逗号分隔")
    ap.add_argument("--lattice", type=int, default=4)
    ap.add_argument("--holdout", type=int, default=2, help="留出多少个相机只做评测")
    ap.add_argument("--fit_seed", type=int, default=0)
    ap.add_argument("--out_dir", default="ffd_out")
    a = ap.parse_args()

    P, views = load_scene(a.scene_dir, a.frame)
    ref = views[0]
    ref_c2w = np.linalg.inv(ref["w2c"])
    Gc = to_cam(P, ref["w2c"])
    rng = np.random.default_rng(1000 + a.frame)
    rest = list(range(1, len(views)))
    hold_i = sorted(rng.choice(rest, a.holdout, replace=False).tolist()) if a.holdout else []
    pool = [i for i in rest if i not in hold_i]
    dirs = {i: np.linalg.inv(views[i]["w2c"])[:3, 2] for i in range(len(views))}
    order = [0]
    while pool:  # 每次加入和已用视角方向差得最远的相机
        nxt = max(pool, key=lambda i: min(np.arccos(np.clip(dirs[i] @ dirs[j], -1, 1)) for j in order))
        order.append(nxt)
        pool.remove(nxt)
    V = {i: View(views[i], ref_c2w, np.random.default_rng(10 + i)) for i in range(len(views))}
    fit_views, hold = [V[i] for i in order], [V[i] for i in hold_i]
    hold_gt = [splat(vw.project(Gc[::3])[0], vw.shape) for vw in hold]
    surfG = surface_idx(P)
    print(f"参考相机 {ref['cam']}；拟合相机顺序 {[views[i]['cam'] for i in order]}；留出相机 {[views[i]['cam'] for i in hold_i]}")

    if a.init_ply:
        Xc0 = to_cam(read_ply_xyz(a.init_ply), ref["w2c"])
        surfY, corr = surface_idx(Xc0), False
    else:
        Xc0, info = make_error(Gc, np.random.default_rng(a.error_seed))
        surfY, corr = surfG, True
        print("人为误差：", info)

    def report(name, Y):
        e = evaluate(Y, Gc, surfY, surfG, hold, hold_gt, corr)
        print(f"{name:22s} " + "  ".join(f"{k}={v:.3f}" for k, v in e.items()))
        return e

    os.makedirs(a.out_dir, exist_ok=True)
    results = {"init": report("初始", Xc0)}
    f = fit_ffd(Xc0, fit_views, n=a.lattice, ffd=False, seed=a.fit_seed)
    results["scale_only"] = report("只调尺度（全部视角）", apply_ffd(Xc0, f))
    f = fit_ffd(Xc0, fit_views[:1], n=a.lattice, opt_scale=False, seed=a.fit_seed, freeze_depth=True)
    results["ffd_1view_tangential"] = report("FFD，1 个视角，只动像平面", apply_ffd(Xc0, f))
    for nv in [int(s) for s in a.views.split(",") if int(s) <= len(fit_views)]:
        f = fit_ffd(Xc0, fit_views[:nv], n=a.lattice, opt_scale=(nv > 1), seed=a.fit_seed)
        Y = apply_ffd(Xc0, f)
        results[f"ffd_{nv}views"] = report(f"尺度+FFD，{nv} 个视角", Y)
        Yw = Y @ ref_c2w[:3, :3].T + ref_c2w[:3, 3]  # 回到世界坐标系
        np.save(os.path.join(a.out_dir, f"corrected_points_{nv}views.npy"), Yw.astype(np.float32))
        np.savez(os.path.join(a.out_dir, f"ffd_params_{nv}views.npz"), D=f["D"], s=f["s"], lo=f["lo"], hi=f["hi"], n=f["n"], ref_c2w=ref_c2w)
    if corr:
        results["oracle"] = report("真值对应（上限）", apply_ffd(Xc0, fit_oracle(Xc0, Gc, n=a.lattice, seed=a.fit_seed)))
    json.dump({k: {kk: float(vv) for kk, vv in v.items()} for k, v in results.items()}, open(os.path.join(a.out_dir, "metrics.json"), "w"), indent=1)
    print("结果已写到", a.out_dir)


if __name__ == "__main__":
    main()
