#!/usr/bin/env python
"""对每个物体的第一帧跑 SAM 3D，并用 MonoPhysics 官方的 make_init_ply 做相机对齐。

SAM 3D 只加载一次、循环复用（make_init_ply.py 文档里推荐的批量用法）。
在 sam3d-objects 环境里、从 sam-3d-objects 仓库根目录运行：

  python run_sam3d_batch.py --sam3d_repo ~/vx/sam-3d-objects --monophysics_code ~/vx/MonoPhysics \
      --mono_root "~/vx/data/MonoPhysics Dataset" --vid_root ~/vx/data/GSO --out ~/vx/out/sam3d_init

每个物体输出到 <out>/<数据集>/<物体>/cam<相机号>/：
  gaussians_cam.ply      对齐并细化后的高斯（该相机的 OpenCV 相机坐标系）
  gaussians_cam_raw.ply  SAM 3D 原始位姿
  compare.png / compare_raw.png   原图 | 渲染 | 叠加（红=渲染轮廓，绿=掩码）
  K.npy                  相机内参
读不了的图（数据集里有 0 字节文件）会跳过并打印 SKIP_BAD。
"""
import argparse, json, os, sys, time, traceback

import numpy as np
import torch
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--sam3d_repo", default="~/vx/sam-3d-objects")
ap.add_argument("--monophysics_code", default="~/vx/MonoPhysics")
ap.add_argument("--mono_root", default="~/vx/data/MonoPhysics Dataset")
ap.add_argument("--vid_root", default="~/vx/data/GSO")
ap.add_argument("--out", default="~/vx/out/sam3d_init")
ap.add_argument("--mono_cams", default="0")
ap.add_argument("--vid_cams", default="0")
ap.add_argument("--only", default="")
a = ap.parse_args()
H = os.path.expanduser
sys.path.insert(0, H(a.monophysics_code))
import make_init_ply as M  # MonoPhysics 官方脚本，原样使用

mono_cams = [int(c) for c in a.mono_cams.split(",") if c != ""]
vid_cams = [int(c) for c in a.vid_cams.split(",") if c != ""]


def ok_file(p):
    return os.path.isfile(p) and os.path.getsize(p) > 100


jobs = []
for sub in ("neohookean", "plasticine"):
    root = os.path.join(H(a.mono_root), sub)
    if not os.path.isdir(root):
        continue
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isfile(os.path.join(d, "camera.json")):
            continue
        cams = json.load(open(os.path.join(d, "camera.json")))
        for cam in mono_cams:
            img = os.path.join(d, "images", f"{cam:03d}_{M.FRAME:03d}.png")
            msk = os.path.join(d, "masks", f"{cam:03d}_{M.FRAME:03d}.png")
            if not (ok_file(img) and ok_file(msk)):
                print("SKIP_BAD", f"monophysics/{sub}/{name}", cam, "(image or mask missing / 0 bytes)", flush=True)
                continue
            rgb = np.array(Image.open(img).convert("RGB"))
            mask = np.array(Image.open(msk).convert("L")) > M.MASK_THR
            K = np.array(cams["cameras"][cam]["intrinsics"], float)
            jobs.append((f"monophysics/{sub}/{name}", M.View(name, cam, rgb, mask, K)))
root = H(a.vid_root)
if os.path.isdir(root):
    try:
        for v in M.DATASETS["vid2sim"](root):
            if v.cam in vid_cams:
                jobs.append((f"vid2sim/{v.object}", v))
    except Exception:
        traceback.print_exc()
jobs = [j for j in jobs if a.only in j[0]]
print("jobs:", [(t, v.cam) for t, v in jobs], flush=True)

pipe, SV = M.load_sam3d(H(a.sam3d_repo))
out_root = H(a.out)
for tag, v in jobs:
    out = f"{out_root}/{tag}/cam{v.cam:02d}"
    if os.path.isfile(out + "/gaussians_cam.ply"):
        print("SKIP", tag, v.cam, flush=True)
        continue
    os.makedirs(out, exist_ok=True)
    try:
        torch.manual_seed(M.SEED)
        np.random.seed(M.SEED)
        t = time.time()
        M.align_view(pipe, SV, v, out)
        np.save(out + "/K.npy", v.K)
        print("DONE", tag, v.cam, round(time.time() - t), "s", flush=True)
    except Exception:
        print("FAILED", tag, v.cam, flush=True)
        traceback.print_exc()
print("BATCH_FINISHED", flush=True)
