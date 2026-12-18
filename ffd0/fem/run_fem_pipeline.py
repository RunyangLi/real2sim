#!/usr/bin/env python3
"""整套流程：单目掩码视频 → 几何 + 物理联合辨识（FEM + 四面体网格），再评测。流程照 MonoPhysics 原代码搭，见 fem_joint.py 文件头。

输入：
  --inp        make_fem_inputs.py 生成的物体目录（camera.json、metadata.json、masks/、surf_<帧>.ply、vol_000.ply）
  --init_ply   SAM 3D 的初始几何（世界坐标点云，例如 ffd0 静态实验输出的 init_aligned_world.ply）
选项：
  --video dataset   用数据集里的掩码视频（真值是 MPM 仿出来的 → 和 FEM 有模型差异）
  --video twin      用同一个 FEM、真值几何和真值参数仿出来的掩码视频（没有模型差异，用来单独检验方法）
  --geom sam3d|gt   起点几何：SAM 3D 重建，或真值几何（当作“几何已知”的参照）
  --opt_geom none|scale|ffd   几何不动 / 只调整体尺度 / 尺度 + FFD
训练只用参考相机（相机 0）的前 16 帧；其余相机和后面的帧只用来评测（和原代码一致）。

输出（--out/<物体>__<video>__<geom>_<opt_geom>/）：metrics.json、history.csv、params.json、rest_world.ply、frames/、compare.png、log.txt
"""
import argparse, csv, glob, json, os, sys, time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import fem_ffd as FE
import fem_joint as FJ
import ffd_geometry_correction as F


def write_ply(path, P):
    P = np.asarray(P, "<f4")
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nend_header\n" % len(P)).encode())
        f.write(P.tobytes())


def read_mask(path):
    if not os.path.exists(path) or os.path.getsize(path) < 100:
        return None
    m = np.array(Image.open(path))
    m = m[..., 0] if m.ndim == 3 else m
    return m > 127


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inp", required=True)
    ap.add_argument("--init_ply", default=None)
    ap.add_argument("--video", default="dataset", choices=["dataset", "twin"])
    ap.add_argument("--geom", default="sam3d", choices=["sam3d", "gt"])
    ap.add_argument("--opt_geom", default="ffd", choices=["none", "scale", "ffd"])
    ap.add_argument("--nv", type=int, default=12)
    ap.add_argument("--sub", type=int, default=3, help="体素填充率用的细分数（1 = 不用填充率）")
    ap.add_argument("--lattice", type=int, default=4)
    ap.add_argument("--n_iters", type=int, default=FJ.ORIG["n_iters"])
    ap.add_argument("--n_train", type=int, default=FJ.ORIG["n_frames"])
    ap.add_argument("--ref_cam", type=int, default=0)
    ap.add_argument("--sim", choices=["fem", "mpm"], default="fem", help="动力学用 FEM 还是 MPM（几何都是网格 + 节点 + FFD）")
    ap.add_argument("--n_particles", type=int, default=8000, help="--sim mpm 时的粒子数（大约）")
    ap.add_argument("--flow", choices=["none", "dis", "oracle"], default="none",
                    help="光流损失：none 不用；dis 用 OpenCV DIS 从 <inp>/images 里参考相机的 RGB 帧估；oracle 用真值轨迹算出的光流（上限对照）")
    ap.add_argument("--w_flow", type=float, default=1.0)
    ap.add_argument("--contact", default="", help='接触参数的 JSON，覆盖 fem_joint.CONTACT，例如 \'{"zeta_c":0.1}\'')
    ap.add_argument("--fix_phys", action="store_true", help="材料参数固定在真值（只辨识几何和初速度）")
    ap.add_argument("--max_minutes", type=float, default=None, help="辨识阶段最多跑多少分钟，超时就用当时的参数评测")
    ap.add_argument("--eval_params", default="", help='不做辨识，只评测给定的参数（JSON：s, E, nu, v0, n_done）。只适用于 opt_geom 为 none 或 scale（没有 FFD 偏移）')
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.flow == "dis" and a.video == "twin":      # 孪生视频没有 RGB 画面，光流只能由真值轨迹算
        a.flow = "oracle"
    name = os.path.basename(os.path.normpath(a.inp))
    tag = f"{name}__{a.video}__{a.geom}_{a.opt_geom}" + ("_fixphys" if a.fix_phys else "")
    odir = os.path.join(a.out, tag)
    os.makedirs(os.path.join(odir, "frames"), exist_ok=True)
    logf = open(os.path.join(odir, "log.txt"), "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n"); logf.flush()

    contact = dict(FJ.CONTACT)
    if a.contact:
        contact.update(json.loads(a.contact))

    # ---------------- 读数据 ----------------
    cam = json.load(open(os.path.join(a.inp, "camera.json")))
    meta = json.load(open(os.path.join(a.inp, "metadata.json")))
    H, Wd = cam["height"], cam["width"]
    cams = {ci: (np.array(c["intrinsics"], float), np.array(c["c2w"], float)[0]) for ci, c in enumerate(cam["cameras"])}
    K, c2w = cams[a.ref_cam]
    w2c = np.linalg.inv(c2w)
    to_cam = lambda X: X @ w2c[:3, :3].T + w2c[:3, 3]
    surf_gt = [F.read_ply_xyz(p) for p in sorted(glob.glob(os.path.join(a.inp, "surf_*.ply")))]
    T_all, T = len(surf_gt), a.n_train
    gt = dict(E=meta["youngs_modulus"], nu=meta["poisson_ratio"], v0=np.array(meta["initial_velocity"], float))
    z_ground = float(meta["boundary_conditions"][0]["point"][2])
    gravity = tuple(meta.get("gravity", FJ.ORIG["gravity"]))
    Gc0 = to_cam(surf_gt[0])
    L = float(np.linalg.norm(Gc0.max(0) - Gc0.min(0)))
    log(f"[{tag}] 真值：E {gt['E']:.3g}  nu {gt['nu']:.3f}  v0 {np.round(gt['v0'], 3).tolist()}；{T_all} 帧，训练用前 {T} 帧；接触参数 {contact}")

    # ---------------- 真值网格（twin 视频、geom=gt 都要用）----------------
    gmesh = FE.voxel_tet_mesh(to_cam(F.read_ply_xyz(os.path.join(a.inp, "vol_000.ply"))), L / a.nv, close=0, fill=False, sub=a.sub)
    gidx, gw = FE.embed(Gc0, gmesh)
    if a.sim == "mpm":      # 真值几何的粒子：数据集第 0 帧的粒子抽稀，嵌进网格
        import mpm_joint as MJ
        Problem = MJ.MPMProblem
        gkw = dict(mat=MJ.material_points(gmesh, a.n_particles, pts=to_cam(F.read_ply_xyz(os.path.join(a.inp, "vol_000.ply"))), volume=meta["total_volume"]))
    else:
        Problem, gkw = FJ.JointProblem, {}
    gprob = Problem(gmesh["nodes"], gmesh["tets"], gidx, gw, c2w, K, z_ground, seed=1, gravity=gravity, contact=contact, tet_w=gmesh["tet_w"], **gkw)
    D8 = np.zeros((8, 3))

    # ---------------- 观测和评测用的真值 ----------------
    eval_cams = [ci for ci in cams if ci != a.ref_cam]
    if a.video == "twin":
        xs_gt, ns = gprob.rollout(1.0, D8, 2, gt["E"], gt["nu"], gt["v0"], T_all)
        surf_ref = [gprob.frame_surface(x) for x in xs_gt]                  # 每帧的真值表面（世界坐标）
        mask_of = lambda ci, k: FE.render_mask(FE.project_np(surf_ref[k], cams[ci][0], np.linalg.inv(cams[ci][1])), (H, Wd))
        log(f"twin：真值视频由 {a.sim.upper()} 仿出（{len(gmesh['nodes'])} 节点，{len(gmesh['tets'])} 四面体，子步 {ns}）")
    else:
        surf_ref = surf_gt
        mask_of = lambda ci, k: read_mask(os.path.join(a.inp, "masks", f"{ci:03d}_{k:03d}.png"))
    train_masks = [mask_of(a.ref_cam, k) for k in range(T)]
    if any(m is None for m in train_masks):
        log("参考相机的训练帧里有坏掩码，退出"); sys.exit(2)
    obs = FE.make_obs(train_masks, np.random.default_rng(0))
    if a.flow != "none":
        if a.flow == "dis":
            import cv2
            imgs = [cv2.imread(os.path.join(a.inp, "images", f"{a.ref_cam:03d}_{k:03d}.png"), cv2.IMREAD_GRAYSCALE) for k in range(T)]
            if any(im is None for im in imgs):
                log(f"找不到 {a.inp}/images 里参考相机的 RGB 帧，退出"); sys.exit(2)
            flow, fvalid = FE.estimate_flow(imgs, train_masks)
        else:                # oracle：由真值轨迹算的光流（孪生视频只能用这个；数据集视频上是上限对照）
            flow, fvalid = FE.oracle_flow(surf_ref[:T], K, w2c, train_masks)
        obs = FE.add_flow(obs, flow, fvalid, a.w_flow)
        log(f"光流（{a.flow}）：相邻帧，可信像素占掩码的比例（各帧平均）{float(np.mean([fvalid[k].sum() / max(train_masks[k - 1].sum(), 1) for k in range(1, T)])):.2f}，权重 {a.w_flow}")

    # ---------------- 待辨识的几何 ----------------
    if a.geom == "gt":
        prob = Problem(gmesh["nodes"], gmesh["tets"], gidx, gw, c2w, K, z_ground, seed=2, gravity=gravity, contact=contact, tet_w=gmesh["tet_w"], **gkw)
    else:
        Ic = to_cam(F.read_ply_xyz(a.init_ply))
        emesh = FE.voxel_tet_mesh(Ic, float(np.linalg.norm(Ic.max(0) - Ic.min(0))) / a.nv, sub=a.sub)
        Is = Ic[FE.surface_idx(Ic)]
        eidx, ew = FE.embed(Is, emesh)
        ekw = dict(mat=MJ.material_points(emesh, a.n_particles)) if a.sim == "mpm" else {}      # SAM 3D 几何的粒子：网格细格子占据里的规则点阵
        prob = Problem(emesh["nodes"], emesh["tets"], eidx, ew, c2w, K, z_ground, seed=2, gravity=gravity, contact=contact, tet_w=emesh["tet_w"], **ekw)
    log(f"待辨识网格：{len(prob.nodes_c)} 节点，{len(prob.tets)} 四面体，{len(prob.surf_idx)} 个嵌入表面点" + (f"；MPM 粒子 {prob.n_particles} 个，网格间距 {prob.dx0:.4f}，窗口 {prob.G}³" if a.sim == "mpm" else ""))

    # ---------------- 联合辨识 ----------------
    init = dict(log10E=np.log10(gt["E"]), nu=gt["nu"]) if a.fix_phys else None
    t0 = time.time()
    if a.eval_params:      # 被中途停掉的运行：用日志里最后一次打印的参数直接评测
        ep = json.loads(a.eval_params)
        r = dict(s=float(ep["s"]), D=D8, n=2, E=float(ep["E"]), nu=float(ep["nu"]), v0=np.array(ep["v0"], float),
                 hist=[dict(it=int(ep.get("n_done", 0)), loss=float("nan"))] * int(ep.get("n_done", 1)), stopped_at=int(ep.get("n_done", 0)))
        log(f"只评测：{ep}")
    else:
        r = FJ.fit_joint(prob, obs, opt_geom=a.opt_geom, lattice=a.lattice, n_iters=a.n_iters, opt_phys=not a.fix_phys, init=init, log=log, max_minutes=a.max_minutes)
    secs = time.time() - t0

    # ---------------- 评测 ----------------
    S0 = prob.surface(prob.rest_c(r["s"], r["D"], r["n"]))
    gm = FE.geometry_metrics(S0, Gc0, L)
    xs, ns = prob.rollout(r["s"], r["D"], r["n"], r["E"], r["nu"], r["v0"], T_all)
    finite = bool(np.isfinite(xs).all())
    surf_est = [prob.frame_surface(x) for x in xs]
    cd = [100 * FE.chamfer(se[::2], sg[::2]) / L if finite else np.nan for se, sg in zip(surf_est, surf_ref)]
    ious = {}
    for ci in [a.ref_cam] + eval_cams:
        Kc, wc = cams[ci][0], np.linalg.inv(cams[ci][1])
        row = []
        for k in range(T_all):
            mg = mask_of(ci, k)
            row.append(np.nan if (mg is None or not finite) else iou(FE.render_mask(FE.project_np(surf_est[k], Kc, wc), (H, Wd)), mg))
        ious[ci] = row
    nov = np.array([ious[ci] for ci in eval_cams])
    m = dict(object=name, video=a.video, geom=a.geom, opt_geom=a.opt_geom, sim=a.sim, flow=a.flow, w_flow=a.w_flow if a.flow != "none" else 0.0, fix_phys=bool(a.fix_phys),
             E_fit=r["E"], E_true=gt["E"], log10E_err=float(np.log10(r["E"]) - np.log10(gt["E"])), nu_fit=r["nu"], nu_true=gt["nu"], nu_err=float(r["nu"] - gt["nu"]),
             v0_fit=np.asarray(r["v0"]).tolist(), v0_true=gt["v0"].tolist(), v0_err=float(np.linalg.norm(np.asarray(r["v0"]) * r["s"] - gt["v0"])),
             s_fit=r["s"], cd_raw=gm["cd_raw"], cd_shape=gm["cd_shape"], s_align=gm["s_align"],
             cd_traj_train=float(np.nanmean(cd[:T])), cd_traj_future=float(np.nanmean(cd[T:])) if T_all > T else np.nan,
             iou_ref_train=float(np.nanmean(ious[a.ref_cam][:T])), iou_novel_train=float(np.nanmean(nov[:, :T])),
             iou_novel_future=float(np.nanmean(nov[:, T:])) if T_all > T else np.nan,
             final_loss=r["hist"][-1]["loss"], seconds=round(secs, 1), n_iters_done=len(r["hist"]), stopped_early=r["stopped_at"] is not None, n_nodes=len(prob.nodes_c), n_tets=len(prob.tets), n_sub_final=ns, gt_diag=L, finite=finite,
             cd_per_frame=[float(v) for v in cd], iou_ref_per_frame=[float(v) for v in ious[a.ref_cam]], iou_novel_per_frame=[float(v) for v in np.nanmean(nov, 0)])
    json.dump(m, open(os.path.join(odir, "metrics.json"), "w"), indent=1)
    with open(os.path.join(odir, "history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(r["hist"][0].keys())); w.writeheader(); w.writerows(r["hist"])
    json.dump(dict(s=r["s"], D=np.asarray(r["D"]).tolist(), n=r["n"], E=r["E"], nu=r["nu"], v0=np.asarray(r["v0"]).tolist(), lo=prob.lo.tolist(), hi=prob.hi.tolist(),
                   _meta=dict(object=name, video=a.video, geom=a.geom, opt_geom=a.opt_geom, ref_cam=a.ref_cam, c2w=c2w.tolist(), K=K.tolist(), z_ground=z_ground, contact=contact, nv=a.nv,
                              formula="X_world = R_ref·( s·(x + W(x; lo, hi, n)·D) ) + t_ref，x 是网格节点（参考相机坐标系）；初速度送进仿真前乘 s")),
              open(os.path.join(odir, "params.json"), "w"))
    write_ply(os.path.join(odir, "rest_world.ply"), prob.to_world(S0) if False else surf_est[0])
    for k in sorted({0, T // 3, 2 * T // 3, T - 1, T_all - 1}):
        write_ply(os.path.join(odir, "frames", f"est_{k:03d}.ply"), surf_est[k])
        write_ply(os.path.join(odir, "frames", f"ref_{k:03d}.ply"), surf_ref[k])

    # 掩码对比图：上排参考相机，下排一个留出相机；绿 = 观测掩码，红 = 估计，黄 = 重合
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ks = [int(v) for v in np.linspace(0, T_all - 1, 8).round()]
        nc = eval_cams[len(eval_cams) // 2]
        fig, axs = plt.subplots(2, len(ks), figsize=(1.6 * len(ks), 3.4))
        for rrow, ci in enumerate((a.ref_cam, nc)):
            Kc, wc = cams[ci][0], np.linalg.inv(cams[ci][1])
            for j, k in enumerate(ks):
                mg = mask_of(ci, k)
                me = FE.render_mask(FE.project_np(surf_est[k], Kc, wc), (H, Wd)) if finite else np.zeros((H, Wd), bool)
                img = np.zeros((H, Wd, 3))
                img[..., 0] = me
                img[..., 1] = mg if mg is not None else 0
                axs[rrow, j].imshow(img); axs[rrow, j].axis("off")
                axs[rrow, j].set_title(f"cam {ci}  f{k}" + ("*" if k >= T else ""), fontsize=7)
        fig.suptitle(f"{tag}   green = observed, red = estimate, yellow = overlap; * = future frames", fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(odir, "compare.png"), dpi=110); plt.close(fig)
    except Exception as e:  # 画图失败不影响结果
        log(f"compare.png 没画成：{e}")

    import resource
    log(f"结果：E {r['E']:.3g}（真值 {gt['E']:.3g}，log10 差 {m['log10E_err']:+.2f}）  nu {r['nu']:.3f}（真值 {gt['nu']:.3f}）  s {r['s']:.3f}  s_align {gm['s_align']:.3f}")
    log(f"      形状误差 {gm['cd_shape']:.2f}%  绝对误差 {gm['cd_raw']:.2f}%  轨迹误差 训练帧 {m['cd_traj_train']:.2f}% / 之后 {m['cd_traj_future']:.2f}%  留出视角 IoU 训练帧 {m['iou_novel_train']:.3f} / 之后 {m['iou_novel_future']:.3f}")
    log(f"用时 {secs:.0f}s，峰值内存 {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
    log("RUN_FINISHED")


if __name__ == "__main__":
    main()
