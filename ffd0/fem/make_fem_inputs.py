#!/usr/bin/env python3
"""把 MonoPhysics 数据集的每个物体压成 FEM 流程要用的小输入包（原数据每个物体有 ~200 MB，这里只留几 MB）。

每个物体输出到 <out>/<材料>__<物体>/：
  camera.json、metadata.json          原样拷贝（相机；真值 E、ν、初速度、重力、地面）
  masks/<相机>_<帧>.png               原样拷贝（0 字节的坏文件跳过）
  images/000_<帧>.png                 参考相机（相机 0）的 RGB 帧，原样拷贝（估光流用）
  surf_<帧>.ply                       真值粒子里的表面粒子（第 0 帧判定，之后每帧取同一批粒子，所以逐点对应）
  vol_000.ply                         第 0 帧全部粒子的随机抽样（建体素网格用）

用法：python make_fem_inputs.py --mono_root "~/vx/data/MonoPhysics Dataset" --out ~/vx/out/fem_inputs
"""
import argparse, glob, os, shutil, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ffd_geometry_correction as F


def write_ply(path, P):
    P = np.asarray(P, "<f4")
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nend_header\n" % len(P)).encode())
        f.write(P.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mono_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_surf", type=int, default=12000)
    ap.add_argument("--n_vol", type=int, default=30000)
    a = ap.parse_args()
    root, out = os.path.expanduser(a.mono_root), os.path.expanduser(a.out)
    rng = np.random.default_rng(0)
    for mat in sorted(os.listdir(root)):
        for obj in sorted(os.listdir(os.path.join(root, mat))):
            d = os.path.join(root, mat, obj)
            frames = sorted(glob.glob(os.path.join(d, "particles", "*.ply")))
            masks = [m for m in sorted(glob.glob(os.path.join(d, "masks", "*.png"))) if os.path.getsize(m) > 100]
            if not frames or not masks or not os.path.exists(os.path.join(d, "camera.json")):
                print("SKIP", mat, obj, f"(particles {len(frames)}, usable masks {len(masks)})", flush=True)
                continue
            o = os.path.join(out, f"{mat}__{obj}")
            os.makedirs(os.path.join(o, "masks"), exist_ok=True)
            for fn in ("camera.json", "metadata.json"):
                if os.path.exists(os.path.join(d, fn)):
                    shutil.copy(os.path.join(d, fn), os.path.join(o, fn))
            for m in masks:
                shutil.copy(m, os.path.join(o, "masks", os.path.basename(m)))
            imgs = sorted(glob.glob(os.path.join(d, "images", "000_*.png")))     # 参考相机（相机 0）的 RGB 帧：估光流用
            if imgs:
                os.makedirs(os.path.join(o, "images"), exist_ok=True)
                for im in imgs:
                    shutil.copy(im, os.path.join(o, "images", os.path.basename(im)))
            P0 = F.read_ply_xyz(frames[0])
            si = F.surface_idx(P0)
            si = si[rng.choice(len(si), min(a.n_surf, len(si)), replace=False)]
            write_ply(os.path.join(o, "vol_000.ply"), P0[rng.choice(len(P0), min(a.n_vol, len(P0)), replace=False)])
            for fp in frames:
                P = P0 if fp == frames[0] else F.read_ply_xyz(fp)
                if len(P) != len(P0):
                    print("  particle count changed at", os.path.basename(fp), "- stop here", flush=True)
                    break
                write_ply(os.path.join(o, "surf_" + os.path.basename(fp)), P[si])
            print("OK", mat, obj, f"frames {len(frames)}, masks {len(masks)}, surface pts {len(si)}", flush=True)
    print("INPUTS_DONE", flush=True)


if __name__ == "__main__":
    main()
