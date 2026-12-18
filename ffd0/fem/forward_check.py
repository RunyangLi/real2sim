#!/usr/bin/env python3
"""前向对照：真值几何 + 真值材料 + 真值初速度，用这里的 FEM 仿一遍，和数据集（MPM 仿的）的表面轨迹比。

用来回答“FEM 和 MPM 两个仿真器本身差多少”——这段差距是辨识再好也消不掉的。
数据集每一帧存的是同一批表面粒子，所以可以逐点比。

用法：python forward_check.py --inp_root ~/vx/out/fem_inputs --out fem_forward_check.csv
输出：每个物体每一帧一行（逐点误差、Chamfer 距离，单位都是真值包围盒对角线的百分比）。
"""
import argparse, csv, glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import fem_ffd as FE
import fem_joint as FJ
import ffd_geometry_correction as F


def check_object(inp, nv=12, sub=3, ref_cam=0, n_train=16, contact=None):
    contact = dict(FJ.CONTACT, **(contact or {}))
    cam = json.load(open(os.path.join(inp, "camera.json")))
    meta = json.load(open(os.path.join(inp, "metadata.json")))
    K, c2w = np.array(cam["cameras"][ref_cam]["intrinsics"], float), np.array(cam["cameras"][ref_cam]["c2w"], float)[0]
    w2c = np.linalg.inv(c2w)
    to_cam = lambda X: X @ w2c[:3, :3].T + w2c[:3, 3]
    surf_gt = [F.read_ply_xyz(p) for p in sorted(glob.glob(os.path.join(inp, "surf_*.ply")))]
    z_ground = float(meta["boundary_conditions"][0]["point"][2])
    gravity = tuple(meta.get("gravity", FJ.ORIG["gravity"]))
    Gc0 = to_cam(surf_gt[0])
    L = float(np.linalg.norm(Gc0.max(0) - Gc0.min(0)))
    mesh = FE.voxel_tet_mesh(to_cam(F.read_ply_xyz(os.path.join(inp, "vol_000.ply"))), L / nv, close=0, fill=False, sub=sub)
    idx, w = FE.embed(Gc0, mesh)
    prob = FJ.JointProblem(mesh["nodes"], mesh["tets"], idx, w, c2w, K, z_ground, seed=1, gravity=gravity, contact=contact, tet_w=mesh["tet_w"])
    xs, n_sub = prob.rollout(1.0, np.zeros((8, 3)), 2, meta["youngs_modulus"], meta["poisson_ratio"], np.array(meta["initial_velocity"], float), len(surf_gt))
    rows, touched = [], False
    c0, v0, gv, fps = surf_gt[0].mean(0), np.array(meta["initial_velocity"], float), np.array(gravity, float), FJ.ORIG["fps"]
    for k, (x, g) in enumerate(zip(xs, surf_gt)):
        s = prob.surface(x)
        t = k / fps                 # 数据集里质心偏离抛体运动超过 0.5% 对角线，就算已经碰到地面
        touched = touched or bool(np.linalg.norm(g.mean(0) - (c0 + v0 * t + 0.5 * gv * t * t)) > 0.005 * L)
        rows.append(dict(object=os.path.basename(inp), frame=k, phase="train" if k < n_train else "future", after_contact=int(touched),
                         point_err_pct=100 * float(np.linalg.norm(s - g, axis=1).mean()) / L, chamfer_pct=100 * FE.chamfer(s[::2], g[::2]) / L,
                         n_nodes=len(mesh["nodes"]), n_tets=len(mesh["tets"]), n_sub=n_sub, E=meta["youngs_modulus"], nu=meta["poisson_ratio"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp_root", required=True, help="make_fem_inputs.py 的输出目录")
    ap.add_argument("--out", required=True)
    ap.add_argument("--objs", default="neohookean__*")
    ap.add_argument("--nv", type=int, default=12)
    ap.add_argument("--sub", type=int, default=3)
    a = ap.parse_args()
    rows = []
    for inp in sorted(glob.glob(os.path.join(os.path.expanduser(a.inp_root), a.objs))):
        r = check_object(inp, a.nv, a.sub)
        rows += r
        tr = [x["point_err_pct"] for x in r if x["phase"] == "train"]; fu = [x["point_err_pct"] for x in r if x["phase"] == "future"]
        ff = [x["point_err_pct"] for x in r if not x["after_contact"]]
        print(f"{os.path.basename(inp)}: 逐点误差 触地前 {np.mean(ff) if ff else float('nan'):.2f}%  训练帧 {np.mean(tr):.2f}%  之后 {np.mean(fu) if fu else float('nan'):.2f}%  （子步 {r[0]['n_sub']}）", flush=True)
    with open(os.path.expanduser(a.out), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
