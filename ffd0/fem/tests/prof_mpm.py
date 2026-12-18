#!/usr/bin/env python3
"""MPM 仿真器的速度：每个子步正向、反向各多少毫秒。

  MPM_THREADS=2 python tests/prof_mpm.py            # CPU
  MPM_ARCH=cuda python tests/prof_mpm.py            # GPU（双精度；MPM_FP=32 用单精度）
第一次运行要编译（CPU 上约 5 分钟），之后有缓存。
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mpm_sim as MS  # noqa: E402

N, M, G, dx = int(os.environ.get("PROF_N", "8000")), 1500, 40, 0.064
rng = np.random.default_rng(0)
a = dx / 2.28
g = np.arange(int(np.ceil(N ** (1 / 3))) + 1) * a
P = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)[:N] + np.array([0.3, 0.2, 0.4])
T = P[rng.choice(N, M, replace=False)]
sim = MS.MPMSim(N, M, grid=G, max_sub=400)
sim.set_scene(np.full(N, a ** 3), 1e5, 0.3, dx)
nf, ns = int(os.environ.get("PROF_NF", "5")), 50
v0 = np.array([0.1, 0.0, -1.0])
for rep in range(2):
    t0 = time.time()
    X, XT, info = sim.rollout(P, v0, T, nf, ns, keep=True)
    t1 = time.time()
    out = sim.backward(np.zeros((nf, N, 3)), np.ones((nf, M, 3)))
    t2 = time.time()
    if rep == 0:
        print("first call (with compile): forward %.1f s, backward %.1f s, ok %s" % (t1 - t0, t2 - t1, info["ok"]), flush=True)
nsub = (nf - 1) * ns
print("arch %s fp %s threads %s: forward %.2f ms/substep, backward %.2f ms/substep (N=%d, M=%d, G=%d^3)  gE %.6e" % (
    os.environ.get("MPM_ARCH", "cpu"), os.environ.get("MPM_FP", "64"), os.environ.get("MPM_THREADS", "1"),
    1e3 * (t1 - t0) / nsub, 1e3 * (t2 - t1) / nsub, N, M, G, float(out["gE"])))
