#!/usr/bin/env python3
"""对 SAM 3D 重建出的初始几何做 FFD 几何校正，并和真值比较（只做几何，不含物理）。

输入：
  --init_root   run_sam3d_batch.py 的输出目录，里面是
                monophysics/<材料>/<物体>/cam00/gaussians_cam.ply       （MonoPhysics 的 make_init_ply 对齐后的结果）
                monophysics/<材料>/<物体>/cam00/gaussians_cam_raw.ply   （SAM 3D 原始位姿）
                vid2sim/<物体>/cam00/gaussians_cam*.ply
                这些 PLY 里的高斯中心都在“那台相机”的 OpenCV 相机坐标系里。
  --mono_root   MonoPhysics 数据集根目录（含 neohookean/、plasticine/）
  --vid_root    Vid2Sim 测试集根目录（含 bell/ 等 12 个物体）

对每个物体：
  1. 读第 0 帧的相机、掩码；MonoPhysics 另读真值粒子 particles/000.ply（Vid2Sim 没有真值几何）。
  2. 初始几何 = SAM 3D 的高斯中心（不透明度 > 0.5）。
  3. 校正：整体尺度 s（沿参考相机射线）+ n×n×n FFD，只用掩码轮廓。分别用 1、3、5、全部可用相机。
     多相机时先在 0.25×~4× 之间粗搜尺度，再精调。
  4. 有真值时再做一次“直接拟合真值表面”的 FFD（3D Chamfer 监督），作为 FFD 表达能力的参考。
  5. 指标：表面 Chamfer（对齐尺度前/后，% 真值包围盒对角线）、留出相机的轮廓 IoU。
输出（--out）：metrics.csv，以及每个物体的初始/校正后点云（PLY）和 FFD 参数（JSON）。
"""
import argparse, glob, json, os, sys, time, traceback

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ffd_geometry_correction as F


# ----------------------------------------------------------------------------- 读写
def read_gaussian_ply(path, min_opacity=0.5):
    """读 3DGS 格式 PLY 的中心坐标；opacity 存的是 logit。"""
    raw = open(path, "rb").read()
    i = raw.find(b"end_header")
    head = raw[:i].decode(errors="replace")
    import re
    n = int(re.search(r"element vertex (\d+)", head).group(1))
    props = re.findall(r"property (\w+) (\w+)", head.split("element vertex")[1].split("element")[0])
    assert "binary_little_endian" in head, "expected a binary little-endian PLY"
    dt = np.dtype([(nm, "<f4" if tp in ("float", "float32") else "<f8") for tp, nm in props])
    a = np.frombuffer(raw[i + len(b"end_header\n"):][: n * dt.itemsize], dtype=dt, count=n)
    xyz = np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)
    if "opacity" in a.dtype.names:
        op = 1.0 / (1.0 + np.exp(-a["opacity"].astype(np.float64)))
        xyz = xyz[op > min_opacity]
    return xyz[np.isfinite(xyz).all(1)]


def write_points_ply(path, P, max_points=20000, seed=0):
    """写一个只含 xyz 的二进制 PLY（抽样到 max_points 个点）。"""
    P = np.asarray(P, np.float32)
    if max_points and len(P) > max_points:
        P = P[np.random.default_rng(seed).choice(len(P), max_points, replace=False)]
    with open(path, "wb") as f:
        f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n".encode())
        f.write(P.astype("<f4").tobytes())


def load_vid2sim(scene_dir):
    """Vid2Sim：transforms_train.json 里每一项是一台相机在 t=0 的位姿（Blender/OpenGL 约定），a_ 图的 alpha 是掩码。"""
    sc = json.load(open(os.path.join(scene_dir, "transforms_train.json")))
    views = []
    for cam, e in enumerate(sc["frames"]):
        img = os.path.join(scene_dir, e["file_path"].replace("m_", "a_") + ".png")
        if not os.path.isfile(img):
            continue
        alpha = np.array(Image.open(img).convert("RGBA"))[..., 3] > 127
        if alpha.sum() < 50:
            continue
        h, w = alpha.shape
        f = 0.5 * w / np.tan(0.5 * sc["camera_angle_x"])
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)
        c2w = np.array(e["transform_matrix"], float) @ np.diag([1.0, -1.0, -1.0, 1.0])  # OpenGL -> OpenCV
        views.append(dict(cam=cam, K=K, w2c=np.linalg.inv(c2w), mask=alpha))
    return views


# ----------------------------------------------------------------------------- 拟合
def coarse_scale(X, views, lo=0.25, hi=4.0, n=41):
    """多视角下粗搜整体尺度（沿参考相机射线），返回轮廓损失最小的 s。"""
    ss = np.exp(np.linspace(np.log(lo), np.log(hi), n))
    loss = [np.mean([vw.loss_grad(s * X)[0] for vw in views]) for s in ss]
    return float(ss[int(np.argmin(loss))])


def fit_views(Xc0, views, n, seed, opt_scale, freeze_depth=False):
    """先粗搜尺度，再用 F.fit_ffd 精调。返回 (校正函数, 记录)。"""
    rng = np.random.default_rng(seed)
    s0 = 1.0
    if opt_scale:
        s0 = coarse_scale(Xc0[rng.choice(len(Xc0), min(3000, len(Xc0)), replace=False)], views)
    fit = F.fit_ffd(s0 * Xc0, views, n=n, opt_scale=opt_scale, seed=seed, freeze_depth=freeze_depth)
    return (lambda P: F.apply_ffd(s0 * P, fit)), dict(s_coarse=s0, s_fit=fit["s"], s_total=s0 * fit["s"], D=fit["D"], lo=fit["lo"], hi=fit["hi"], n=fit["n"])


def fit_chamfer(Xc0, Gs, n=4, iters=(150, 250), lr=0.01, lam_s=0.0005, lam_m=0.0001, n_fit=20000, seed=0):
    """用 3D Chamfer 把初始几何拟合到真值表面点 Gs（没有逐点对应）。先做一次尺度+平移的粗对齐。"""
    rng = np.random.default_rng(seed)
    X = Xc0[rng.choice(len(Xc0), min(n_fit, len(Xc0)), replace=False)]
    G = Gs[rng.choice(len(Gs), min(n_fit, len(Gs)), replace=False)]
    s0 = float(np.linalg.norm(G.max(0) - G.min(0)) / np.linalg.norm(X.max(0) - X.min(0)))  # 包围盒对角线之比
    X = s0 * X
    ext = (s0 * Xc0).max(0) - (s0 * Xc0).min(0)
    L = np.linalg.norm(ext)
    lo, hi = (s0 * Xc0).min(0) - 0.1 * ext, (s0 * Xc0).max(0) + 0.1 * ext
    treeG = cKDTree(G)
    D = np.tile(G.mean(0) - X.mean(0), (8, 1))  # 平移初值
    ncur = 2
    for ns, nit in [(2, iters[0]), (n, iters[1])]:
        if ns != ncur:
            D = F.elevate(D, ncur, ns)
            ncur = ns
        W = F.bernstein_W(X, lo, hi, ns)
        E = F.lattice_edges(ns)
        cs = lam_s * (ns - 1) ** 2 / (len(E) * L ** 2)
        cm = lam_m / (ns ** 3 * L ** 2)
        D0 = D.copy()
        m1, m2 = np.zeros_like(D), np.zeros_like(D)
        for it in range(1, nit + 1):
            Z = X + W @ D
            d1, i1 = treeG.query(Z)
            d2, i2 = cKDTree(Z).query(G)
            gZ = 2 * (Z - G[i1]) / (len(Z) * L ** 2)
            np.add.at(gZ, i2, 2 * (Z[i2] - G) / (len(G) * L ** 2))
            dE = D[E[:, 0]] - D[E[:, 1]]
            gR = np.zeros_like(D)
            np.add.at(gR, E[:, 0], 2 * cs * dE)
            np.add.at(gR, E[:, 1], -2 * cs * dE)
            g = W.T @ gZ + gR + 2 * cm * (D - D0)
            a = lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * it / nit)))
            m1 = 0.9 * m1 + 0.1 * g
            m2 = 0.999 * m2 + 0.001 * g * g
            D = D - a * L * (m1 / (1 - 0.9 ** it)) / (np.sqrt(m2 / (1 - 0.999 ** it)) + 1e-12)
    fit = dict(D=D, s=1.0, lo=lo, hi=hi, n=ncur)
    return (lambda P: F.apply_ffd(s0 * P, fit)), dict(s_coarse=s0, s_fit=1.0, s_total=s0, D=D, lo=lo, hi=hi, n=ncur)


# ----------------------------------------------------------------------------- 评测
def mask_iou(Yc, views):
    out = []
    for vw in views:
        occ = F.splat(vw.project(Yc[:: max(1, len(Yc) // 40000)])[0], vw.shape)
        out.append((occ & vw.mask_bool).sum() / max((occ | vw.mask_bool).sum(), 1))
    return float(np.mean(out)) if out else float("nan")


def scale_aligned_chamfer(Yc, Gs, rng):
    """对齐尺度（绕参考相机中心）后的 Chamfer；返回 (cd_shape, cd_raw, s_align)，单位同输入。"""
    from scipy.optimize import minimize_scalar
    a = Yc[rng.choice(len(Yc), min(6000, len(Yc)), replace=False)]
    b = Gs[rng.choice(len(Gs), min(6000, len(Gs)), replace=False)]
    r = minimize_scalar(lambda q: F.chamfer(np.exp(q) * a, b), bounds=(np.log(0.1), np.log(10.0)), method="bounded", options=dict(xatol=1e-3))
    sa = float(np.exp(r.x))
    Ys = Yc[rng.choice(len(Yc), min(30000, len(Yc)), replace=False)]
    return F.chamfer(sa * Ys, Gs), F.chamfer(Ys, Gs), sa


def process(tag, dataset, views_raw, ref_cam, init_path, Pgt, a, rows, out_dir, frame=0):
    """一个物体、一种初始几何（raw 或 aligned）。"""
    views_raw = sorted(views_raw, key=lambda v: (v["cam"] != ref_cam, v["cam"]))  # 参考相机放最前
    assert views_raw[0]["cam"] == ref_cam, f"reference camera {ref_cam} has no mask"
    ref = views_raw[0]
    ref_c2w = np.linalg.inv(ref["w2c"])
    Xc0 = read_gaussian_ply(init_path)  # 已在参考相机坐标系
    rng = np.random.default_rng(1000 + frame)
    rest = list(range(1, len(views_raw)))
    hold_i = sorted(rng.choice(rest, min(a.holdout, len(rest) - 1), replace=False).tolist())
    pool = [i for i in rest if i not in hold_i]
    dirs = {i: np.linalg.inv(views_raw[i]["w2c"])[:3, 2] for i in range(len(views_raw))}
    order = [0]
    while pool:
        nxt = max(pool, key=lambda i: min(np.arccos(np.clip(dirs[i] @ dirs[j], -1, 1)) for j in order))
        order.append(nxt)
        pool.remove(nxt)
    V = {}
    for i in range(len(views_raw)):
        V[i] = F.View(views_raw[i], ref_c2w, np.random.default_rng(10 + i))
        V[i].mask_bool = views_raw[i]["mask"]
    fit_views_all, hold = [V[i] for i in order], [V[i] for i in hold_i]

    Gs = hold_gt = None
    Ldiag = float("nan")
    if Pgt is not None:
        Gc = F.to_cam(Pgt, ref["w2c"])
        Gs = Gc[F.surface_idx(Pgt)]
        Ldiag = float(np.linalg.norm(Gc.max(0) - Gc.min(0)))
        hold_gt = [F.splat(vw.project(Gc[::3])[0], vw.shape) for vw in hold]

    def record(cond, nv, Y, info=None, dt=0.0):
        r = dict(dataset=dataset, object=tag, init=os.path.basename(init_path).replace("gaussians_cam", "sam3d").replace(".ply", ""),
                 condition=cond, n_views=nv, n_cams_total=len(views_raw), n_init_points=len(Xc0), seconds=round(dt, 1),
                 s_total=(info or {}).get("s_total", 1.0), iou_hold_mask=mask_iou(Y, hold), iou_ref_mask=mask_iou(Y, fit_views_all[:1]))
        if Gs is not None:
            cs, cr, sa = scale_aligned_chamfer(Y, Gs, np.random.default_rng(0))
            ious = []
            for vw, gm in zip(hold, hold_gt):
                occ = F.splat(vw.project(Y[:: max(1, len(Y) // 40000)])[0], vw.shape)
                ious.append((occ & gm).sum() / max((occ | gm).sum(), 1))
            r.update(cd_shape=100 * cs / Ldiag, cd_raw=100 * cr / Ldiag, s_align=sa, iou_hold_gt=float(np.mean(ious)), gt_diag=Ldiag)
        rows.append(r)
        print("  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ("init", "condition", "n_views", "cd_shape", "cd_raw", "s_align", "s_total", "iou_hold_gt", "iou_hold_mask")}, flush=True)
        return r

    odir = os.path.join(out_dir, tag.replace("/", "__"))
    os.makedirs(odir, exist_ok=True)
    kind = "raw" if init_path.endswith("_raw.ply") else "aligned"
    to_world = lambda Y: Y @ ref_c2w[:3, :3].T + ref_c2w[:3, 3]
    if a.conds == "mono_tan":  # 只补做“单视角、只动像平面”这一项
        t = time.time()
        fn, info = fit_views(Xc0, fit_views_all[:1], a.lattice, a.seed, opt_scale=False, freeze_depth=True)
        Y = fn(Xc0)
        record("ffd_silhouette_tangential", 1, Y, info, time.time() - t)
        write_points_ply(os.path.join(odir, f"ffd_{kind}_1view_tangential_world.ply"), to_world(Y))
        return
    record("init", 0, Xc0)
    write_points_ply(os.path.join(odir, f"init_{kind}_world.ply"), to_world(Xc0))
    if Pgt is not None and kind == "aligned":
        write_points_ply(os.path.join(odir, "gt_surface_world.ply"), Pgt[F.surface_idx(Pgt)])
    params = {}
    nvs = sorted({v for v in [1, 3, 5, len(fit_views_all)] if v <= len(fit_views_all)})
    for nv in nvs:
        t = time.time()
        fn, info = fit_views(Xc0, fit_views_all[:nv], a.lattice, a.seed, opt_scale=(nv > 1))
        Y = fn(Xc0)
        record("ffd_silhouette", nv, Y, info, time.time() - t)
        write_points_ply(os.path.join(odir, f"ffd_{kind}_{nv}views_world.ply"), to_world(Y))
        params[f"silhouette_{nv}views"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in info.items()}
    if Gs is not None:
        t = time.time()
        fn, info = fit_chamfer(Xc0, Gs, n=a.lattice, seed=a.seed)
        Y = fn(Xc0)
        record("ffd_gt3d", 0, Y, info, time.time() - t)
        write_points_ply(os.path.join(odir, f"ffd_{kind}_gt3d_world.ply"), to_world(Y))
        params["gt3d"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in info.items()}
    params["_meta"] = dict(ref_cam=ref_cam, ref_c2w=ref_c2w.tolist(), fit_cams=[views_raw[i]["cam"] for i in order], hold_cams=[views_raw[i]["cam"] for i in hold_i],
                           formula="x_world = R_ref * ( s_fit * ( s_coarse*x + W(s_coarse*x; lo, hi, n) @ D ) ) + t_ref ; x 是参考相机坐标系里的初始点")
    json.dump(params, open(os.path.join(odir, f"ffd_params_{kind}.json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_root", required=True)
    ap.add_argument("--mono_root", default="")
    ap.add_argument("--vid_root", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lattice", type=int, default=4)
    ap.add_argument("--holdout", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--conds", default="all", help="all，或 mono_tan（只补做单视角切向校正，写到 metrics_mono_tan*.csv）")
    ap.add_argument("--shard", default="0/1", help="i/n：只做第 i 份（共 n 份），用于多进程并行；各份写各自的 metrics_shard<i>.csv")
    a = ap.parse_args()
    shard_i, shard_n = [int(x) for x in a.shard.split("/")]
    os.makedirs(a.out, exist_ok=True)
    rows = []
    jobs = []
    for cam_dir in sorted(glob.glob(os.path.join(a.init_root, "monophysics", "*", "*", "cam*"))):
        sub, obj = cam_dir.split(os.sep)[-3:-1]
        jobs.append(("monophysics", f"{sub}/{obj}", cam_dir, os.path.join(a.mono_root, sub, obj)))
    for cam_dir in sorted(glob.glob(os.path.join(a.init_root, "vid2sim", "*", "cam*"))):
        obj = cam_dir.split(os.sep)[-2]
        jobs.append(("vid2sim", obj, cam_dir, os.path.join(a.vid_root, obj)))
    jobs = [j for j in jobs if a.only in j[1]][shard_i::shard_n]
    csv_name = "metrics.csv" if shard_n == 1 else f"metrics_shard{shard_i}.csv"
    if a.conds != "all":
        csv_name = csv_name.replace("metrics", "metrics_" + a.conds)
    for dataset, tag, cam_dir, scene_dir in jobs:
        ref_cam = int(os.path.basename(cam_dir)[3:])
        for init in ("gaussians_cam.ply", "gaussians_cam_raw.ply"):
            p = os.path.join(cam_dir, init)
            if not os.path.isfile(p):
                continue
            print(f"[{dataset}] {tag} cam{ref_cam:02d} {init}", flush=True)
            try:
                if dataset == "monophysics":
                    Pgt, views = F.load_scene(scene_dir, a.frame)
                else:
                    Pgt, views = None, load_vid2sim(scene_dir)
                process(f"{dataset}/{tag}", dataset, views, ref_cam, p, Pgt, a, rows, a.out, a.frame)
            except Exception:
                print("FAILED", tag, init, flush=True)
                traceback.print_exc()
            # 每做完一个就落盘
            if rows:
                keys = sorted({k for r in rows for k in r})
                with open(os.path.join(a.out, csv_name), "w") as f:
                    f.write(",".join(keys) + "\n")
                    for r in rows:
                        f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
    print("EVAL_FINISHED", len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
