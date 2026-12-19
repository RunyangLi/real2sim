#!/usr/bin/env python
"""检验“格点学习率为 0 的网格 + FFD”和官方 --freeze_geometry 是不是同一回事：
两种运行结束时保存的粒子位置，都应当和初始粒子（particle_cache）一位不差。

    python check_frozen.py ~/vx/mono/out_check/CHICKEN_NESTING/cam00 freeze2 ffd0b
"""
import os, sys

import numpy as np
from plyfile import PlyData


def xyz(p):
    v = PlyData.read(p)["vertex"]
    return np.stack([np.asarray(v[k]) for k in ("x", "y", "z")], 1)


mdir = os.path.expanduser(sys.argv[1])
ref = xyz(os.path.join(mdir, "particle_cache", "frame_000.ply"))
print(f"particle_cache: {ref.shape[0]} particles, dtype {ref.dtype}")
for arm in sys.argv[2:]:
    got = xyz(os.path.join(mdir, f"run_{arm}", "gs.ply"))
    same_n = got.shape == ref.shape
    d = float(np.abs(got - ref).max()) if same_n else float("nan")
    print(f"run_{arm}: {got.shape[0]} particles; max |position - initial| = {d:.3e}; bit-identical: {same_n and bool((got == ref).all())}")
    z = os.path.join(mdir, f"run_{arm}", "mesh_ffd.npz")
    if os.path.isfile(z):
        m = np.load(z)
        print(f"  mesh_ffd.npz: lattice {int(m['n'])}^3, max |dC| = {np.abs(m['dC']).max():.3e}, max node move = {np.abs(m['nodes'] - m['nodes0']).max():.3e}")
