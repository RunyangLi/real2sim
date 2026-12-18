#!/usr/bin/env python3
"""前向对照（MPM 版）：真值材料 + 真值初速度，用这里的 MPM 仿一遍，和数据集（也是 MPM 仿的）的表面轨迹逐点比。

两种粒子：
  --mode mesh       粒子从真值几何的四面体网格里生成（联合辨识时用的就是这种）；--nv 控制网格粗细
  --mode particles  直接用数据集第 0 帧的粒子（随机抽样的那 3 万个），不经过网格；用来单独检验 MPM 本身

用法：python mpm_forward_check.py --inp_root ~/vx/out/fem_inputs --out mpm_forward_check.csv --mode mesh --nv 12 16
"""
import argparse, csv, glob, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import fem_ffd as FE
import fem_joint as FJ
import mpm_joint as MJ
import mpm_sim as MS
import ffd_geometry_correction as F


def check_object(inp, mode="mesh", nv=12, sub=3, ref_cam=0, n_train=16, dx_abs=None, dx_rel=None, n_particles=None):
    cam = json.load(open(os.path.join(inp, "camera.json")))
    meta = json.load(open(os.path.join(inp, "metadata.json")))
    K, c2w = np.array(cam["cameras"][ref_cam]["intrinsics"], float), np.array(cam["cameras"][ref_cam]["c2w"], float)[0]
    w2c = np.linalg.inv(c2w)
    to_cam = lambda X: X @ w2c[:3, :3].T + w2c[:3, 3]
    surf_gt = [F.read_ply_xyz(p).astype(float) for p in sorted(glob.glob(os.path.join(inp, "surf_*.ply")))]
    T = len(surf_gt)
    z_ground = float(meta["boundary_conditions"][0]["point"][2])
    gravity = tuple(meta.get("gravity", FJ.ORIG["gravity"]))
    E, nu, v0 = meta["youngs_modulus"], meta["poisson_ratio"], np.array(meta["initial_velocity"], float)
    L = float(np.linalg.norm(surf_gt[0].max(0) - surf_gt[0].min(0)))
    vol0 = F.read_ply_xyz(os.path.join(inp, "vol_000.ply")).astype(float)
    if mode == "particles" and n_particles and n_particles < len(vol0):       # 再随机抽稀（看分辨率的影响）
        vol0 = vol0[np.random.default_rng(0).choice(len(vol0), n_particles, replace=False)]
    t0 = time.time()
    if mode == "mesh":
        mesh = FE.voxel_tet_mesh(to_cam(vol0), L / nv, close=0, fill=False, sub=sub)
        idx, w = FE.embed(to_cam(surf_gt[0]), mesh)
        mat = MJ.material_points(mesh, n_particles or 8000, pts=to_cam(vol0), volume=meta["total_volume"])
        prob = MJ.MPMProblem(mesh["nodes"], mesh["tets"], idx, w, c2w, K, z_ground, seed=1, gravity=gravity, tet_w=mesh["tet_w"], mat=mat)
        XT, n_sub = prob.rollout(1.0, np.zeros((8, 3)), 2, E, nu, v0, T)
        n_p, dx, vol_tot = prob.n_particles, prob.dx0, float(prob.geom(1.0, np.zeros((8, 3)), 2)[1].sum())
    else:
        # 网格间距：默认按原代码的规则从粒子间距算；也可以直接给（--dx），或者给成数据集粒子间距的倍数（--dx_rel）
        dx = dx_abs or (dx_rel * meta["particle_size"] if dx_rel else MJ.optimal_dx(vol0))
        A = np.concatenate([vol0, surf_gt[0]])
        G = int(np.ceil(1.4 * np.linalg.norm(A.max(0) - A.min(0)) / dx)) + 8
        sim = MS.MPMSim(len(vol0), len(surf_gt[0]), G, max_sub=MJ.N_SUB_LEVELS[-1], gravity=gravity, z_ground=z_ground)
        vol = np.full(len(vol0), meta["total_volume"] / len(vol0))
        mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
        need = (1.0 / FJ.ORIG["fps"]) * np.sqrt((lam + 2 * mu) / 1000.0) / (MJ.CFL * dx)
        n_sub = next((v for v in MJ.N_SUB_LEVELS if v >= need), MJ.N_SUB_LEVELS[-1])
        while True:
            sim.set_scene(vol, E, nu, dx)
            _, XT, info = sim.rollout(vol0, v0, surf_gt[0], T, n_sub, keep=False)
            if info["ok"] or n_sub >= MJ.N_SUB_LEVELS[-1]:
                break
            n_sub = next(v for v in MJ.N_SUB_LEVELS if v > n_sub)
        n_p, vol_tot = len(vol0), float(vol.sum())
        if not info["ok"]:
            XT = np.concatenate([XT, np.full((T - len(XT),) + XT.shape[1:], np.nan)])
    secs = time.time() - t0
    rows, touched = [], False
    c0, gv, fps = surf_gt[0].mean(0), np.array(gravity, float), FJ.ORIG["fps"]
    for k, (s, g) in enumerate(zip(XT, surf_gt)):
        t = k / fps                  # 数据集里质心偏离抛体运动超过 0.5% 对角线，就算已经碰到地面
        touched = touched or bool(np.linalg.norm(g.mean(0) - (c0 + v0 * t + 0.5 * gv * t * t)) > 0.005 * L)
        rows.append(dict(object=os.path.basename(inp), sim="mpm", mode=mode, nv=nv if mode == "mesh" else "", frame=k, phase="train" if k < n_train else "future", after_contact=int(touched),
                         point_err_pct=100 * float(np.linalg.norm(s - g, axis=1).mean()) / L, n_particles=n_p, dx=dx, n_sub=n_sub,
                         volume=vol_tot, volume_true=meta["total_volume"], seconds=round(secs, 1), E=E, nu=nu))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp_root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--objs", default="neohookean__*"); ap.add_argument("--mode", choices=["mesh", "particles"], default="mesh")
    ap.add_argument("--nv", type=int, nargs="+", default=[12]); ap.add_argument("--sub", type=int, default=3); ap.add_argument("--dx", type=float, default=None); ap.add_argument("--dx_rel", type=float, default=None); ap.add_argument("--n_particles", type=int, default=None); ap.add_argument("--mass_eps_rel", type=float, default=None, help="1e-4 = 原代码的取值")
    a = ap.parse_args()
    if a.mass_eps_rel is not None:
        MS.MASS_EPS_REL = a.mass_eps_rel
        MS.MPMSim.set_scene.__defaults__ = (a.mass_eps_rel,)
    rows = []
    for inp in sorted(glob.glob(os.path.join(os.path.expanduser(a.inp_root), a.objs))):
        for nv in (a.nv if a.mode == "mesh" else [0]):
            r = check_object(inp, a.mode, nv, a.sub, dx_abs=a.dx, dx_rel=a.dx_rel, n_particles=a.n_particles)
            rows += r
            m = lambda sel: float(np.mean([x["point_err_pct"] for x in r if sel(x)] or [np.nan]))
            print(f"{os.path.basename(inp)} [{a.mode}{'' if a.mode != 'mesh' else ' nv=%d' % nv}]: 粒子 {r[0]['n_particles']}  dx {r[0]['dx']:.4f}  子步 {r[0]['n_sub']}  体积 {r[0]['volume']:.4f}（真值 {r[0]['volume_true']:.4f}）  "
                  f"逐点误差 触地前 {m(lambda x: not x['after_contact']):.2f}%  训练帧 {m(lambda x: x['phase'] == 'train'):.2f}%  之后 {m(lambda x: x['phase'] == 'future'):.2f}%  （{r[0]['seconds']} s）", flush=True)
    with open(os.path.expanduser(a.out), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
