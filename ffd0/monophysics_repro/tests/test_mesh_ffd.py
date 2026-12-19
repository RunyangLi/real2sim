"""
Self-check of lib/mesh_ffd.py (NumPy core; no GPU, no torch needed).

    python tests/test_mesh_ffd.py [particles.npy]

Without an argument it uses a synthetic particle cloud (an ellipsoid with an arm, 100k points).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lib.mesh_ffd import MeshFFDCore, bernstein_W, elevate  # noqa: E402

rng = np.random.default_rng(0)
if len(sys.argv) > 1:
    P = np.load(sys.argv[1]).astype(np.float64)
else:
    a = rng.normal(size=(400_000, 3))
    a = a[np.linalg.norm(a, axis=1) < 2.0][:80_000] * np.array([0.20, 0.14, 0.10])
    b = np.stack([rng.uniform(0.2, 0.7, 20_000), rng.normal(0, 0.02, 20_000), rng.normal(0, 0.02, 20_000)], 1)
    P = np.concatenate([a, b]) + np.array([0.1, -0.2, 2.5])

core = MeshFFDCore(P, nv=16, n=2)
L = core.diag
print(f"particles {len(P)}, diagonal {L:.4f}, voxel {core.mesh['h']:.4f}, nodes {len(core.nodes0)}, tets {len(core.tets)}")
ok = True


def check(name, value, tol):
    global ok
    good = value <= tol
    ok &= bool(good)
    print(f"  {name}: {value:.2e}  (tolerance {tol:.0e})  {'ok' if good else 'FAIL'}")


# 1) every particle is reproduced by its barycentric coordinates
check("embedding error / diagonal", core.embed_err / L, 1e-12)
check("weights: min is >= 0 (shown: -min)", max(0.0, -core.w.min()), 1e-12)
check("weights: |sum - 1|", np.abs(core.w.sum(1) - 1).max(), 1e-12)

# 2) M . dC equals "move the nodes by the lattice, then interpolate inside the tets"
dC = rng.normal(scale=0.05 * L, size=(8, 3))
d_M = core.displacement(dC)
nodes = core.nodes(dC)
d_ref = (nodes[core.idx] * core.w[..., None]).sum(1) - P
check("M.dC vs nodes-then-interpolate / diagonal", np.abs(d_M - d_ref).max() / L, 1e-12)
check("dC = 0 gives zero displacement", np.abs(core.displacement(np.zeros((8, 3)))).max(), 0.0)

# 3) gradient pulled back to the lattice: M^T g against finite differences of a nonlinear scalar function
f = lambda D: np.sin(3.0 * (P + core.displacement(D))).sum()
g = core.pull_grad(3.0 * np.cos(3.0 * (P + d_M)))
v = rng.normal(size=dC.shape)
eps = 1e-6 * L
fd = (f(dC + eps * v) - f(dC - eps * v)) / (2 * eps)
check("pulled-back gradient vs finite differences (relative)", abs((g * v).sum() - fd) / abs(fd), 1e-7)

# 4) lattice refinement 2^3 -> 4^3 keeps the displacement field
dC4 = elevate(dC, 2, 4)
core.set_lattice(4)
d_M4 = core.displacement(dC4)
check("refinement 2^3 -> 4^3 changes the displacement by (/ diagonal)", np.abs(d_M4 - d_M).max() / L, 1e-12)

# 5) for information: FFD through the mesh vs FFD applied to each particle directly
for n, D in ((2, dC), (4, rng.normal(scale=0.05 * L, size=(64, 3)))):
    core.set_lattice(n)
    direct = bernstein_W(P, core.lo, core.hi, n) @ D
    via_mesh = core.displacement(D)
    rel = np.linalg.norm(via_mesh - direct, axis=1).max() / np.linalg.norm(direct, axis=1).max()
    print(f"  info: lattice {n}^3, through the mesh vs directly on the particles, max difference / max displacement = {rel:.3f}")

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
