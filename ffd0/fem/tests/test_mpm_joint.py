#!/usr/bin/env python3
"""mpm_joint.py 的自检：整条链（尺度、FFD → 节点 → 粒子 → MPM → 示踪点 → 轮廓损失）的梯度和有限差分对一遍。
用法：python tests/test_mpm_joint.py <fem_inputs>/neohookean__BIRD_RATTLE
（检验时把网格间距 dx 固定住：dx 按设计不参与求导，但有限差分会把它的变化也算进去。）"""
import glob, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import jax.numpy as jnp
import fem_ffd as FE, fem_joint as FJ, mpm_joint as MJ, ffd_geometry_correction as F
from PIL import Image

inp, T, nv = sys.argv[1], 9, 8
cam = json.load(open(os.path.join(inp, "camera.json"))); meta = json.load(open(os.path.join(inp, "metadata.json")))
K, c2w = np.array(cam["cameras"][0]["intrinsics"], float), np.array(cam["cameras"][0]["c2w"], float)[0]
w2c = np.linalg.inv(c2w); to_cam = lambda X: X @ w2c[:3, :3].T + w2c[:3, 3]
surf0 = F.read_ply_xyz(sorted(glob.glob(os.path.join(inp, "surf_*.ply")))[0]).astype(float)
L = float(np.linalg.norm(surf0.max(0) - surf0.min(0)))
mesh = FE.voxel_tet_mesh(to_cam(F.read_ply_xyz(os.path.join(inp, "vol_000.ply")).astype(float)), L / nv, close=0, fill=False, sub=3)
idx, w = FE.embed(to_cam(surf0), mesh)
prob = MJ.MPMProblem(mesh["nodes"], mesh["tets"], idx, w, c2w, K, float(meta["boundary_conditions"][0]["point"][2]), seed=2, n_loss=400, tet_w=mesh["tet_w"])
masks = [np.array(Image.open(os.path.join(inp, "masks", f"000_{k:03d}.png"))) for k in range(T)]
obs = FE.make_obs([(m[..., 0] if m.ndim == 3 else m) > 127 for m in masks], np.random.default_rng(0))
rng = np.random.default_rng(1)
s, D, l10E, xnu = 1.03, rng.normal(0, 0.004 * prob.L, (8, 3)), 5.6, float(FJ.x_from_nu(0.3))
v0 = np.array(meta["initial_velocity"], float) + 0.1
dx_fixed = MJ.optimal_dx(prob.geom(s, D, 2)[0]); MJ.optimal_dx = lambda P, k=8: dx_fixed
n_sub = prob.n_sub_for(s, D, 2, 10 ** l10E, 0.3)
f = prob.loss_fn(2, obs, n_sub); wf = jnp.ones(T)
t0 = time.time(); (val, (data, per, hmin)), g = f(s, D, l10E, xnu, v0, wf)
print(f"particles {prob.n_particles}, tracers {len(prob.loss_idx)}, grid {prob.G}^3, dx {dx_fixed:.4f}, substeps {n_sub}, loss {val:.6e}, first contact frame {np.nonzero(hmin < 0)[0][:1]}, {time.time() - t0:.1f} s")
ev = lambda **kw: f(kw.get("s", s), kw.get("D", D), kw.get("l10E", l10E), kw.get("xnu", xnu), kw.get("v0", v0), wf)[0][0]
dD = rng.normal(size=D.shape); rows = []
def fd(name, ad, fn, eps):
    v = (fn(eps) - fn(-eps)) / (2 * eps); rows.append((name, ad, v, abs(ad - v) / max(abs(v), 1e-30)))
# 初速度送进仿真前乘的是“不参与求导”的 s（原代码的做法），所以差分时把 v0 反向缩一下，让实际初速度不变
fd("s", g[0], lambda e: ev(s=s + e, v0=v0 * s / (s + e)), 2e-5)
fd("FFD dir", float((g[1] * dD).sum()), lambda e: ev(D=D + e * dD), 2e-6 * prob.L)
fd("log10 E", g[2], lambda e: ev(l10E=l10E + e), 1e-3)
fd("nu (x)", g[3], lambda e: ev(xnu=xnu + e), 1e-3)
for d in range(3):
    fd(f"v0[{d}]", g[4][d], lambda e: ev(v0=v0 + e * np.eye(3)[d]), 1e-4)
worst = 0
for name, ad, v, rel in rows:
    print(f"  {name:9s} adjoint {ad:+.6e}   finite diff {v:+.6e}   rel diff {rel:.1e}"); worst = max(worst, rel)
print("worst rel diff", f"{worst:.1e}", "PASS" if worst < 2e-3 else "FAIL")
