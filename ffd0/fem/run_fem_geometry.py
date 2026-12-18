#!/usr/bin/env python3
"""FEM + 网格版的几何校正实验（孪生实验：真值视频也由同一个 FEM 仿出来）。

对一个物体：
  1. 真值几何 = 数据集第 0 帧的真值表面（gt_surface_world.ply）→ 体素四面体网格 → FEM 仿一段“下落-着地-回弹”，
     从参考相机渲染出掩码序列。这就是“观测到的单目视频”。
  2. 待校正的几何：
       --mode synth   在真值网格上人为加“单目重建式”的误差（整体尺度 + 沿视线拉伸 + 平滑扭曲）
       --mode sam3d   用 SAM 3D 的重建（init_aligned_world.ply）另建一套网格
  3. 几种校正方式，都只用参考相机这一个视角：
       static_1view   只用第 0 帧的轮廓（不仿真），调 FFD            ← 之前实验里“没用”的那种
       dyn_scale      用整段视频，只调整体尺度
       dyn_ffd        用整段视频，调尺度 + FFD（先 2×2×2 再 n×n×n）
       dyn_ffd_E      同上，但材料刚度 E 也未知（从错的初值一起优化）
  4. 指标：静止形状的表面 Chamfer（对齐尺度前/后，% 真值包围盒对角线）、需要的尺度修正 s_align、
     整段运动的表面 Chamfer（cd_traj）。

用法（在 ffd0/fem/ 下）：
  python run_fem_geometry.py --obj_dir <含 gt_surface_world.ply 等的物体目录> --intrinsics ../results/sam3d/init_preview/intrinsics.json \
      --mode sam3d --out out_fem
"""
import argparse, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import fem_ffd as FE
import ffd_geometry_correction as F


def read_ply(path):
    return F.read_ply_xyz(path)


def write_ply(path, P):
    P = np.asarray(P, "<f4")
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nend_header\n" % len(P)).encode())
        f.write(P.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obj_dir", required=True)
    ap.add_argument("--intrinsics", required=True, help="intrinsics.json（键是 <数据集>/<材料>/<物体>/cam00）")
    ap.add_argument("--mode", default="sam3d", choices=["synth", "sam3d"])
    ap.add_argument("--seed", type=int, default=0, help="synth 模式下人为误差的随机种子")
    ap.add_argument("--nv", type=int, default=12, help="包围盒对角线方向大约分多少个体素")
    ap.add_argument("--lattice", type=int, default=4)
    ap.add_argument("--drop", type=float, default=0.25, help="下落高度（× 包围盒对角线）")
    ap.add_argument("--iters", default="40,60,100", help="尺度 / 2³ FFD / n³ FFD 各迭代多少次")
    ap.add_argument("--conds", default="static_1view,dyn_scale,dyn_ffd,dyn_ffd_E")
    ap.add_argument("--E_wrong", type=float, default=3.0, help="dyn_ffd_E 里 E 的初值是真值的多少倍")
    ap.add_argument("--n_loss", type=int, default=1500)
    ap.add_argument("--frames", type=int, default=FE.DEFAULT_PHYS["n_frames"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    it_s, it_2, it_n = [int(v) for v in a.iters.split(",")]
    conds = a.conds.split(",")
    name = os.path.basename(os.path.normpath(a.obj_dir))
    tag = f"{name}__{a.mode}" + (f"__seed{a.seed}" if a.mode == "synth" else "")
    odir = os.path.join(a.out, tag)
    os.makedirs(odir, exist_ok=True)
    logf = open(os.path.join(odir, "log.txt"), "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n"); logf.flush()

    # ---- 读数据 ----
    meta = json.load(open(os.path.join(a.obj_dir, "ffd_params_aligned.json")))["_meta"]
    c2w = np.array(meta["ref_c2w"], float)
    w2c = np.linalg.inv(c2w)
    K = np.array(json.load(open(a.intrinsics))[name.replace("__", "/") + "/cam00"], float)
    to_cam = lambda X: X @ w2c[:3, :3].T + w2c[:3, 3]
    to_world = lambda X: X @ c2w[:3, :3].T + c2w[:3, 3]
    Gw = read_ply(os.path.join(a.obj_dir, "gt_surface_world.ply"))
    Gc = to_cam(Gw)
    L = float(np.linalg.norm(Gc.max(0) - Gc.min(0)))
    phys = dict(FE.DEFAULT_PHYS); phys["n_frames"] = a.frames
    z_ground = float(Gw[:, 2].min() - a.drop * L)
    shape = (512, 512)

    # ---- 真值：网格、仿真、掩码视频 ----
    gmesh = FE.voxel_tet_mesh(Gc, L / a.nv)
    gidx, gw = FE.embed(Gc, gmesh)
    gt = FE.Problem(gmesh["nodes"], gmesh["tets"], gidx, gw, c2w, K, z_ground, phys, n_loss=a.n_loss, seed=1)
    t0 = time.time()
    xs_gt = gt.forward()
    log(f"[{tag}] 真值网格：{len(gmesh['nodes'])} 节点，{len(gmesh['tets'])} 四面体；仿真 {phys['n_frames']} 帧 × {phys['n_sub']} 子步，{time.time()-t0:.1f}s")
    if not np.isfinite(xs_gt).all():
        log("真值仿真发散，退出"); sys.exit(2)
    masks = gt.render(xs_gt, shape)
    obs = FE.make_obs(masks, np.random.default_rng(0))
    gt_traj = [to_cam(gt.surface(x)) for x in xs_gt]          # 每帧的真值表面（参考相机坐标系）
    Gs = gt_traj[0]

    # ---- 待校正的几何 ----
    info = {}
    if a.mode == "synth":
        nodes0, info = F.make_error(gmesh["nodes"], np.random.default_rng(a.seed))
        est = FE.Problem(nodes0, gmesh["tets"], gidx, gw, c2w, K, z_ground, phys, n_loss=a.n_loss, seed=2)
    else:
        Ic = to_cam(read_ply(os.path.join(a.obj_dir, "init_aligned_world.ply")))
        Li = float(np.linalg.norm(Ic.max(0) - Ic.min(0)))
        emesh = FE.voxel_tet_mesh(Ic, Li / a.nv)
        Is = Ic[FE.surface_idx(Ic)]
        eidx, ew = FE.embed(Is, emesh)
        est = FE.Problem(emesh["nodes"], emesh["tets"], eidx, ew, c2w, K, z_ground, phys, n_loss=a.n_loss, seed=2)
    log(f"待校正网格：{len(est.nodes_c)} 节点，{len(est.tets)} 四面体，{len(est.surf_idx)} 个嵌入表面点；误差信息 {info}")

    rows, params = [], {}

    def evaluate(cond, ls, D, n, E, secs, loss=np.nan, dyn=True):
        Xc = est.rest_nodes_c(ls, D, n)
        S = est.surface(Xc)
        m = FE.geometry_metrics(S, Gs, L)
        cd_traj = np.nan
        if dyn:
            xs = est.forward(ls, D, n, E)
            if np.isfinite(xs).all():
                cd_traj = 100 * float(np.mean([FE.chamfer(to_cam(est.surface(x))[::3], g[::3]) for x, g in zip(xs, gt_traj)])) / L
        row = dict(object=name, mode=a.mode, seed=a.seed if a.mode == "synth" else -1, cond=cond, s_fit=float(np.exp(ls)), E_fit=float(E), E_true=phys["E"],
                   cd_raw=m["cd_raw"], cd_shape=m["cd_shape"], s_align=m["s_align"], cd_traj=cd_traj, loss=float(loss), seconds=round(secs, 1),
                   n_nodes=len(est.nodes_c), n_tets=len(est.tets), gt_diag=L, true_scale_error=info.get("scale", np.nan), true_depth_stretch=info.get("depth_stretch", np.nan))
        rows.append(row)
        params[cond] = dict(ls=float(ls), s=float(np.exp(ls)), D=np.asarray(D).tolist(), n=int(n), E=float(E), lo=est.lo.tolist(), hi=est.hi.tolist())
        write_ply(os.path.join(odir, f"rest_{cond}_world.ply"), to_world(S))
        log(f"  => {cond:13s} s_fit {np.exp(ls):.3f}  cd_raw {m['cd_raw']:.2f}%  cd_shape {m['cd_shape']:.2f}%  s_align {m['s_align']:.3f}  cd_traj {cd_traj:.2f}%  ({secs:.0f}s)")
        return row

    D8 = np.zeros((8, 3))
    write_ply(os.path.join(odir, "gt_rest_world.ply"), to_world(Gs))
    evaluate("init", 0.0, D8, 2, phys["E"], 0.0)
    hist_all = []

    if "static_1view" in conds:      # 只用第 0 帧的轮廓，尺度不可观测所以固定
        t0 = time.time()
        r = FE.fit(est, obs, [("ffd", 2, it_2), ("ffd", a.lattice, it_n)], opt_scale=False, dynamic=False, log=log)
        evaluate("static_1view", r["ls"], r["D"], r["n"], phys["E"], time.time() - t0, r["hist"][-1]["loss"])
        hist_all += [dict(h, cond="static_1view") for h in r["hist"]]

    ls_dyn, r_scale = 0.0, None
    if any(c.startswith("dyn") for c in conds):   # 先粗搜尺度（只做正向仿真），再用梯度细调
        t0 = time.time()
        grid = np.geomspace(0.5, 2.0, 17)
        ls_dyn, losses = FE.scale_search(est, obs, grid, log=log)
        log(f"  粗搜尺度：最好的是 s = {np.exp(ls_dyn):.3f}（{time.time()-t0:.0f}s）")
        r_scale = FE.fit(est, obs, [("scale", 2, it_s)], ls0=ls_dyn, log=log)
        evaluate("dyn_scale", r_scale["ls"], r_scale["D"], 2, phys["E"], time.time() - t0, r_scale["hist"][-1]["loss"])
        hist_all += [dict(h, cond="dyn_scale") for h in r_scale["hist"]]
        params["dyn_scale"]["grid"] = grid.tolist(); params["dyn_scale"]["grid_loss"] = [float(v) for v in losses]

    if "dyn_ffd" in conds:
        t0 = time.time()
        r = FE.fit(est, obs, [("ffd", 2, it_2), ("ffd", a.lattice, it_n)], ls0=r_scale["ls"], log=log)
        evaluate("dyn_ffd", r["ls"], r["D"], r["n"], phys["E"], time.time() - t0, r["hist"][-1]["loss"])
        hist_all += [dict(h, cond="dyn_ffd") for h in r["hist"]]

    if "dyn_ffd_E" in conds:         # 材料也未知：E 从错的初值出发，和几何一起优化
        t0 = time.time()
        lE0 = float(np.log(phys["E"] * a.E_wrong))
        r = FE.fit(est, obs, [("scale", 2, it_s), ("ffd", 2, it_2), ("ffd", a.lattice, it_n)], ls0=ls_dyn, lE0=lE0, opt_E=True, log=log)
        evaluate("dyn_ffd_E", r["ls"], r["D"], r["n"], r["E"], time.time() - t0, r["hist"][-1]["loss"])
        hist_all += [dict(h, cond="dyn_ffd_E") for h in r["hist"]]

    import csv
    for fn, data in (("metrics.csv", rows), ("history.csv", hist_all)):
        keys = sorted({k for d in data for k in d}, key=lambda k: list(data[0].keys()).index(k) if k in data[0] else 99)
        with open(os.path.join(odir, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(data)
    params["_meta"] = dict(object=name, mode=a.mode, seed=a.seed, c2w=c2w.tolist(), K=K.tolist(), z_ground=z_ground, phys=phys, nv=a.nv, drop=a.drop, error=info,
                           formula="X_world = R_ref·( s·(x + W(x; lo, hi, n)·D) ) + t_ref，x 是待校正网格节点（参考相机坐标系）")
    json.dump(params, open(os.path.join(odir, "params.json"), "w"))
    import resource
    log(f"峰值内存 {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
    log("RUN_FINISHED")


if __name__ == "__main__":
    main()
