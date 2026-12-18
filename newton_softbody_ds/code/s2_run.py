"""Stage 2 QC runs. usage: python s2_run.py CASE S I EDGE [tag]
CASE: uni (frictionless uniaxial compression, g=0), poke (vertical poke, fixed per-world trajectory), drop (2 m drop).
Saves logs/s2/{CASE}_S{S}_I{I}_e{EDGE}.npz"""
import sys, os, json, time, numpy as np, warp as wp, trimesh
from common import *
from sim_core import Group, pose_table

CASE, S, I, EDGE = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
dev = os.environ.get("NSD_DEV", "cuda:0")
OUT = f"{ROOT}/logs/s2"; os.makedirs(OUT, exist_ok=True)
KE = float(os.environ.get("NSD_KE", "2e4"))
tag = f"{CASE}_S{S}_I{I}_e{EDGE:g}" + ("" if KE == 2e4 else f"_ke{KE:g}") + (f"_a{os.environ['NSD_SLOW']}" if CASE == "drop" and os.environ.get("NSD_SLOW") else "")
log_pid("s2_run " + tag)
A = 0.155; PR = 0.001
cache = f"{OUT}/cube_e{EDGE:g}.npz"
if os.path.exists(cache):
    z = np.load(cache); V, T = z["V"], z["T"]
else:
    box = trimesh.creation.box(extents=[A, A, A]); V, T = tetwild(box.vertices, box.faces, edge_length_abs=EDGE)
    V = V - (V.max(0) + V.min(0)) / 2; np.savez(cache, V=V, T=T)
Es = [2e3, 5e4, 5e5]; nus = [0.3, 0.45, 0.49]
combos = [(E, nu) for nu in nus for E in Es]
W = len(combos); RHO = 40.0
t_start = time.time()

if CASE == "uni":
    Es_u = [5e3, 5e4, 5e5]; combos = [(E, nu) for nu in nus for E in Es_u]
    Vw = V.copy(); Vw[:, 2] += A / 2 + PR
    worlds = [dict(V=Vw, T=T, E=E, nu=nu, rho=RHO, damp=0.0, mu_table=0.0, mu_tool=0.0) for E, nu in combos]
    HZ = 0.01
    tools = [dict(kind="box", half=(0.15, 0.15, HZ))]
    g = Group(worlds, tools, device=dev, iterations=I, particle_radius=PR, gravity=0.0, contact_ke=KE)
    fps, dur, strain = 30, 3.0, 0.25
    z_top0 = A + 2 * PR + HZ  # plate centre when its bottom face touches the top particles' contact radius
    vel = strain * A / dur

    def pose_fn(t):
        z = z_top0 - vel * min(t, dur)
        p = np.zeros((W, 1, 7)); p[:, 0, 2] = z; p[:, 0, 6] = 1.0
        v = np.zeros((W, 1, 6)); v[:, 0, 2] = -vel if t < dur else 0.0
        return p, v
    nfr = int(dur * fps)
elif CASE == "poke":
    Vw = V.copy(); Vw[:, 2] += A / 2 + PR
    worlds = [dict(V=Vw, T=T, E=E, nu=nu, rho=RHO, damp=0.0, mu_table=0.5, mu_tool=0.3) for E, nu in combos]
    RR, HH = 0.010, 0.096
    tools = [dict(kind="cylinder", radius=RR, half_height=HH)]
    g = Group(worlds, tools, device=dev, iterations=I, particle_radius=PR, contact_ke=KE)
    d = np.array([min(0.3 * A, 15.0 * (1 - nu ** 2) / (2 * E * RR)) for E, nu in combos])
    v = 0.03; gap0 = 0.002; hold = 0.3
    t1 = (gap0 + d) / v; t2 = t1 + hold; t3 = t2 + t1
    z_tip0 = A + 2 * PR + gap0

    def pose_fn(t):
        down = np.where(t < t1, v * t, np.where(t < t2, gap0 + d, np.maximum(0.0, gap0 + d - v * (t - t2))))
        vz = np.where(t < t1, -v, np.where(t < t2, 0.0, np.where(t < t3, v, 0.0)))
        p = np.zeros((W, 1, 7)); p[:, 0, 2] = z_tip0 - down + HH; p[:, 0, 6] = 1.0
        vv = np.zeros((W, 1, 6)); vv[:, 0, 2] = vz
        return p, vv
    fps = 30; nfr = int(np.ceil(t3.max() * fps)) + 6
elif CASE == "drop":
    rng = np.random.default_rng(7); Rm = trimesh.transformations.random_rotation_matrix(rng.random(3))[:3, :3]
    Vr = V @ Rm.T; Vr[:, 2] += -Vr[:, 2].min() + 2.0 + PR
    fps = 60; nfr_total = 60
    # analytic free fall (rigid, undeformed, exact) until 1 cm above the table, then VBD -- float32 cannot resolve
    # g*dt^2 increments at 2 m height for small dt
    f0, t0 = freefall_split(Vr[:, 2].min(), fps, nfr_total, pr=PR)
    Vs = Vr.copy(); Vs[:, 2] -= 0.5 * G * t0 ** 2
    worlds = [dict(V=Vs, T=T, E=E, nu=nu, rho=RHO, damp=0.0, mu_table=0.5, mu_tool=0.3, v0=(0.0, 0.0, -G * t0)) for E, nu in combos]
    nfr = nfr_total - f0
    dt = 1.0 / fps / S; gap = max(0.005, 1.5 * 6.5 * dt)
    g = Group(worlds, [], device=dev, iterations=I, particle_radius=PR, soft_contact_gap=gap, contact_ke=KE)
    pose_fn = lambda t: (np.zeros((W, 0, 7)), np.zeros((W, 0, 6)))
else:
    raise SystemExit("bad case")

bad = {"nan": False}
def stop_fn(f, X):
    if not np.isfinite(X).all():
        bad["nan"] = True; return True
    return False
if CASE == "drop" and os.environ.get("NSD_SLOW"):
    out = g.run_graph_adaptive(fps, nfr, int(os.environ["NSD_SLOW"]), S); bad["nan"] = out["aborted"]
elif os.environ.get("NSD_GRAPH", "1") == "1":
    PT, VT = pose_table(pose_fn, fps, nfr, S); out = g.run_graph(fps, nfr, S, PT, VT, force_hz=120); bad["nan"] = out["aborted"]
else:
    out = g.run(fps, nfr, S, pose_fn, force_hz=120, stop_fn=stop_fn)
if CASE == "drop":   # prepend the analytic free-fall frames
    Xp, Pp, ns = freefall_prefix(out["X"][0], g.mass_w, t0, fps, f0)
    pre = np.stack([np.tile(Vr, (W, 1)) + np.array([0, 0, -0.5 * G * (k / fps) ** 2]) for k in range(f0)]).astype(np.float32)
    out["X"] = np.concatenate([pre, out["X"]], 0)
    out["F"] = np.concatenate([np.zeros((ns,) + out["F"].shape[1:]), out["F"]], 0)
    out["T"] = np.concatenate([np.zeros((ns,) + out["T"].shape[1:]), out["T"]], 0)
    out["P"] = np.concatenate([Pp[:-1], out["P"]], 0)
res, Fsum = g.balance(out)
np.savez_compressed(f"{OUT}/{tag}.npz", X=np.stack(g.split(out["X"]), 0).astype(np.float32), F=out["F"], T=out["T"], P=out["P"],
                    res=res, mass=g.mass_w, combos=np.array(combos), V=V, T_=T, wall=out["wall"], nan=bad["nan"], S=S, I=I, edge=EDGE, fps=fps)
msg = dict(tag=tag, wall_s=round(out["wall"], 1), nv=len(V), W=W, nan=bad["nan"], frames=nfr)
print("S2RUN", json.dumps(msg), flush=True)
progress("s2_" + tag, time.time() - t_start, not bad["nan"], json.dumps(msg))
