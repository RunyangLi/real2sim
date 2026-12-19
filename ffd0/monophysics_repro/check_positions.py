#!/usr/bin/env python
"""比较几次运行结束时保存的粒子位置（gs.ply），先去掉“绕质心的均匀缩放 + 平移”。

    python check_positions.py ~/vx/mono/out_check/CHICKEN_NESTING/cam00 freeze2 freeze freeze3 ffd0b ffd

第一个臂是参照。保存的位置里含有各次运行自己优化出的整体缩放，所以不能直接逐位比较；
去掉缩放和平移后，冻结几何的运行之间应当只剩 float32 的舍入。
"""
import os, sys

import numpy as np
from plyfile import PlyData


def xyz(mdir, arm):
    v = PlyData.read(os.path.join(mdir, f"run_{arm}", "gs.ply"))["vertex"]
    return np.stack([np.asarray(v[k]) for k in "xyz"], 1).astype(np.float64)


mdir, ref_arm, arms = os.path.expanduser(sys.argv[1]), sys.argv[2], sys.argv[3:]
r = xyz(mdir, ref_arm)
rc = r - r.mean(0)
print("extent of the particle set:", np.ptp(r, 0).round(3))
for a in arms:
    g = xyz(mdir, a)
    gc = g - g.mean(0)
    s = float((gc * rc).sum() / (rc * rc).sum())  # best uniform scale about the centroid
    res = gc - s * rc
    print(f"{a}: scale vs {ref_arm} = {s:.6f}; residual after removing scale + shift: max {np.abs(res).max():.2e}, rms {np.sqrt((res**2).mean()):.2e}")
