"""
Self-check of the mesh + FFD step as GaussianModel runs it (torch, CPU is enough).

    python tests/test_mesh_ffd_torch.py [particles.npy]

scene/gaussian_model.py cannot be imported without CUDA, gsplat and the knn module, so
the three methods under test (setup_mesh_ffd, step_mesh_ffd, refine_mesh_ffd) are taken
from its source text and attached to a stand-in object that has the same attributes.
"""

import ast
import os
import sys

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

src = open(os.path.join(ROOT, "scene", "gaussian_model.py")).read()
cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "GaussianModel")
wanted = ("setup_mesh_ffd", "step_mesh_ffd", "refine_mesh_ffd")
methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
assert len(methods) == len(wanted)
ns = {"torch": torch}
exec(compile(ast.Module(body=methods, type_ignores=[]), "gaussian_model.py (mesh + FFD methods)", "exec"), ns)


class Stand_in:
    setup_mesh_ffd, step_mesh_ffd, refine_mesh_ffd = (ns[k] for k in wanted)

    def __init__(self, P):
        self._xyz = torch.nn.Parameter(torch.as_tensor(P, dtype=torch.float32))
        self.adam_betas = (0.8, 0.98)
        self.ffd = None
        self.ffd_optimizer = None


rng = np.random.default_rng(0)
if len(sys.argv) > 1:
    P = np.load(sys.argv[1])
else:
    a = rng.normal(size=(400_000, 3))
    a = a[np.linalg.norm(a, axis=1) < 2.0][:80_000] * np.array([0.20, 0.14, 0.10])
    b = np.stack([rng.uniform(0.2, 0.7, 20_000), rng.normal(0, 0.02, 20_000), rng.normal(0, 0.02, 20_000)], 1)
    P = np.concatenate([a, b]) + np.array([0.1, -0.2, 2.5])
ok = True


def check(name, value, tol):
    global ok
    good = value <= tol
    ok &= bool(good)
    print(f"  {name}: {value:.2e}  (tolerance {tol:.0e})  {'ok' if good else 'FAIL'}")


LR = 1e-3
gs = Stand_in(P)
x0 = gs._xyz.detach().clone()
L = float((x0.max(0).values - x0.min(0).values).norm())
gs.setup_mesh_ffd(LR, nv=16, n=2)

# 1) nothing moves while the lattice offsets are zero (this is what makes "lr = 0" equal to --freeze_geometry)
check("setup leaves the particles unchanged (max abs difference)", float((gs._xyz.detach() - x0).abs().max()), 0.0)
gs._xyz.grad = torch.zeros_like(x0)
gs.step_mesh_ffd()
check("a step with zero gradient leaves the particles unchanged", float((gs._xyz.detach() - x0).abs().max()), 0.0)
gs0 = Stand_in(P)
gs0.setup_mesh_ffd(0.0, nv=16, n=2)
for _ in range(3):
    gs0._xyz.grad = torch.randn_like(x0)
    gs0.step_mesh_ffd()
check("steps with learning rate 0 leave the particles unchanged", float((gs0._xyz.detach() - x0).abs().max()), 0.0)
gs._xyz.grad = torch.randn_like(x0)
gs.step_mesh_ffd(optimize=False)
check("a step with optimize=False leaves the particles unchanged", float((gs._xyz.detach() - x0).abs().max()), 0.0)
check("... and clears the particle gradient (1 if not cleared)", float(gs._xyz.grad is not None), 0.0)

# 2) the gradient handed to the lattice optimizer equals autograd through x = x0 + M . dC
dC_true = torch.as_tensor(rng.normal(scale=0.03 * L, size=(8, 3)), dtype=torch.float32)
target = x0 + gs.ffd.M @ dC_true


def loss_of(x):
    return 0.5 * ((x - target) ** 2).sum()


with torch.no_grad():
    gs.ffd.dC.copy_(torch.as_tensor(rng.normal(scale=0.01 * L, size=(8, 3)), dtype=torch.float32))
    gs._xyz.copy_(gs.ffd.positions())
auto = torch.autograd.grad(loss_of(gs.ffd.positions()), gs.ffd.dC)[0]
loss_of(gs._xyz).backward()
pulled = gs.ffd.grad_from_particles(gs._xyz.grad)
check("pulled-back gradient vs autograd (relative)", float((pulled - auto).norm() / auto.norm()), 1e-5)

# 3) one Adam step moves every particle by at most the learning rate; the particles stay x0 + M . dC
x_before = gs._xyz.detach().clone()
gs.step_mesh_ffd()
move = (gs._xyz.detach() - x_before).norm(dim=1).max()
check("largest particle move in one step, as a multiple of sqrt(3) * lr (must be <= 1)", float(move / (3**0.5 * LR)), 1.0 + 1e-3)
check("particles equal x0 + M . dC after the step", float((gs._xyz.detach() - gs.ffd.positions().detach()).abs().max()), 0.0)

# 4) the optimization goes down, on the 2^3 lattice and after refinement to 4^3
losses = []
for it in range(120):
    if it == 60:
        x_pre = gs._xyz.detach().clone()
        gs.refine_mesh_ffd(4)
        check("refinement 2^3 -> 4^3 changes the particles by (/ diagonal)", float((gs.ffd.positions().detach() - x_pre).abs().max()) / L, 1e-6)
        check("refinement leaves _xyz itself untouched", float((gs._xyz.detach() - x_pre).abs().max()), 0.0)
    gs._xyz.grad = None
    loss = loss_of(gs._xyz)
    loss.backward()
    losses.append(float(loss.detach()))
    gs.step_mesh_ffd()
print(f"  loss: start {losses[0]:.3e}, before refinement {losses[59]:.3e}, end {losses[-1]:.3e}")
check("loss at the end / loss at the start", losses[-1] / losses[0], 0.05)
check("lattice has 64 control points after refinement (0 if so)", float(gs.ffd.dC.shape[0] != 64), 0.0)

# 5) regularizer gradient vs autograd
gs2 = Stand_in(P)
gs2.setup_mesh_ffd(LR, nv=16, n=4, lam_s=0.3, lam_m=0.07)
with torch.no_grad():
    gs2.ffd.dC.copy_(torch.as_tensor(rng.normal(scale=0.02 * L, size=(64, 3)), dtype=torch.float32))
e = gs2.ffd.edges
reg = 0.3 * ((gs2.ffd.dC[e[:, 0]] - gs2.ffd.dC[e[:, 1]]) ** 2).sum() + 0.07 * (gs2.ffd.dC**2).sum()
auto = torch.autograd.grad(reg, gs2.ffd.dC)[0]
got = gs2.ffd.grad_from_particles(torch.zeros_like(x0))
check("regularizer gradient vs autograd (relative)", float((got - auto).norm() / auto.norm()), 1e-5)

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
