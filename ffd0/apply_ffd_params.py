#!/usr/bin/env python3
"""把保存下来的 FFD 参数施加到点上，得到校正后的几何。

每个物体目录（results/sam3d/objects/<物体>/）里有：
    init_aligned_world.ply / init_raw_world.ply    SAM 3D 的初始点（世界坐标，2 万个点）
    ffd_params_aligned.json / ffd_params_raw.json  FFD 参数
参数含义（JSON 里每个键一套）：
    x_cam   = R_ref^T · (x_world − t_ref)                         # 先转到参考相机坐标系
    y_cam   = s_fit · ( s_coarse·x_cam + W(s_coarse·x_cam) · D )   # 整体尺度 + FFD
    y_world = R_ref · y_cam + t_ref
    W 是 n×n×n Bernstein 权重，格点包围盒是 [lo, hi]（参考相机坐标系），D 是 n³×3 的控制点偏移。
    R_ref、t_ref 来自 _meta.ref_c2w（OpenCV 相机：x 右、y 下、z 前）。

用法：
  # 1) 把初始点校正出来，并和仓库里存的结果核对
  python apply_ffd_params.py --object_dir results/sam3d/objects/monophysics__neohookean__PEEKABOO_ROLLER \
      --init aligned --key silhouette_3views --check
  # 2) 对自己的点（世界坐标 PLY，比如网格顶点、物理粒子）施加同一个变形
  python apply_ffd_params.py --object_dir ... --init aligned --key silhouette_10views \
      --points my_points_world.ply --out my_points_corrected.ply

--key 可选：silhouette_1views / silhouette_3views / silhouette_5views / silhouette_<N>views（N=全部拟合相机数）/ gt3d（只有 MonoPhysics 有）。
依赖：numpy, scipy, pillow（和 ffd_geometry_correction.py 一样）。
"""
import argparse, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ffd_geometry_correction as F


def apply_params(X_world, p, ref_c2w):
    """X_world: (N,3) 世界坐标；p: JSON 里的一套参数；返回校正后的世界坐标。"""
    c2w = np.asarray(ref_c2w, float)
    R, t = c2w[:3, :3], c2w[:3, 3]
    lo, hi, D, n = np.asarray(p["lo"], float), np.asarray(p["hi"], float), np.asarray(p["D"], float), int(p["n"])
    Xc = (np.asarray(X_world, float) - t) @ R            # = R^T (x - t)
    out = np.empty_like(Xc)
    for i in range(0, len(Xc), 20000):
        blk = p["s_coarse"] * Xc[i:i + 20000]
        out[i:i + 20000] = p["s_fit"] * (blk + F.bernstein_W(blk, lo, hi, n) @ D)
    return out @ R.T + t


def write_ply(path, P):
    P = np.asarray(P, "<f4")
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nend_header\n" % len(P)).encode())
        f.write(P.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--object_dir", required=True)
    ap.add_argument("--init", default="aligned", choices=["aligned", "raw"], help="aligned=MonoPhysics 位姿对齐后的 SAM 3D；raw=SAM 3D 原始位姿")
    ap.add_argument("--key", default="silhouette_3views")
    ap.add_argument("--points", default=None, help="自己的点（世界坐标 PLY）；不给就用 init_<init>_world.ply")
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", action="store_true", help="和目录里已有的 ffd_*_world.ply 逐点比较")
    a = ap.parse_args()

    params = json.load(open(os.path.join(a.object_dir, f"ffd_params_{a.init}.json")))
    keys = [k for k in params if k != "_meta"]
    if a.key not in params:
        sys.exit(f"没有 {a.key}；可选：{keys}")
    src = a.points or os.path.join(a.object_dir, f"init_{a.init}_world.ply")
    X = F.read_ply_xyz(src)
    Y = apply_params(X, params[a.key], params["_meta"]["ref_c2w"])
    p = params[a.key]
    print(f"{a.key}: s_total = {p['s_total']:.4f}, 控制点偏移最大 {np.abs(np.asarray(p['D'])).max():.4f}, 点数 {len(X)}")
    if a.check and not a.points:
        stem = "gt3d" if a.key == "gt3d" else a.key.replace("silhouette_", "")
        ref = F.read_ply_xyz(os.path.join(a.object_dir, f"ffd_{a.init}_{stem}_world.ply"))
        print(f"和已存结果的最大偏差：{np.abs(ref - Y).max():.2e}（世界坐标单位）")
    if a.out:
        write_ply(a.out, Y)
        print("已写出", a.out)


if __name__ == "__main__":
    main()
