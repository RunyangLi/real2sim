#!/usr/bin/env python3
"""mpm_sim.py 的自检：一个小方块掉到地面上，反传的梯度和有限差分对一遍。"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mpm_sim as MS

rng = np.random.default_rng(0)
h = 0.02
g = np.arange(8) * h
P = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) + rng.normal(0, 0.002, (512, 3)) + np.array([0.3, 0.2, 0.07])
T = P[rng.choice(len(P), 40, replace=False)] + rng.normal(0, 0.004, (40, 3))
vol = np.full(len(P), h ** 3) * rng.uniform(0.8, 1.2, len(P))
dx, n_frames, n_sub = 0.04, 5, 60
sim = MS.MPMSim(len(P), len(T), grid=24, max_sub=80, chunk=25)
A = rng.normal(size=(n_frames, len(T), 3)); B = rng.normal(size=(n_frames, len(P), 3)) * 0.1

def run(P, T, vol, E, nu, v0, grad=False):
    sim.set_scene(vol, E, nu, dx)
    X, XT, info = sim.rollout(P, v0, T, n_frames, n_sub, keep=grad)
    assert info["ok"], info
    L = float((A * XT).sum() + (B * X).sum() + 0.5 * (XT ** 2).sum())
    if not grad:
        return L, info
    return L, info, sim.backward(B, A + XT)

E, nu, v0 = 2.0e4, 0.3, np.array([0.3, -0.2, -1.5])
t0 = time.time(); L, info, G = run(P, T, vol, E, nu, v0, grad=True); t1 = time.time()
print(f"loss {L:.6f}  hmin per frame {np.round(info['hmin'], 3)}  ({t1 - t0:.1f} s incl. compile)")
dP, dT, dV = rng.normal(size=P.shape), rng.normal(size=T.shape), rng.normal(size=vol.shape) * h ** 3
rows = []
def fd(name, f, ad, eps):
    fdv = (f(eps) - f(-eps)) / (2 * eps); rows.append((name, ad, fdv, abs(ad - fdv) / max(abs(fdv), 1e-30)))
fd("E",   lambda e: run(P, T, vol, E * (1 + e), nu, v0)[0], G["gE"] * E, 1e-4)
fd("nu",  lambda e: run(P, T, vol, E, nu + e, v0)[0], G["gnu"], 1e-5)
for d in range(3):
    u = np.eye(3)[d]; fd(f"v0[{d}]", lambda e: run(P, T, vol, E, nu, v0 + e * u)[0], G["gv0"].sum(0)[d], 1e-5)
fd("x0 dir", lambda e: run(P + e * dP, T, vol, E, nu, v0)[0], float((G["gx0"] * dP).sum()), 1e-6)
fd("tracer dir", lambda e: run(P, T + e * dT, vol, E, nu, v0)[0], float((G["gxt0"] * dT).sum()), 1e-6)
fd("vol dir", lambda e: run(P, T, vol + e * dV, E, nu, v0)[0], float((G["gvol"] * dV).sum()), 1e-4)
worst = 0
for name, ad, fdv, rel in rows:
    print(f"  {name:11s} adjoint {ad:+.8e}   finite diff {fdv:+.8e}   rel diff {rel:.1e}"); worst = max(worst, rel)
print("contact reached:", bool((info["hmin"] < 0).any()), " worst rel diff", f"{worst:.1e}", "PASS" if worst < 1e-4 else "FAIL")
sys.exit(0 if worst < 1e-4 else 1)
