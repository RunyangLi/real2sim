"""Shared helpers for the Newton soft-body dataset pipeline."""
import os, json, time, numpy as np, warp as wp, newton
from newton.solvers import SolverVBD, SolverBase

ROOT = os.environ.get("NSD_ROOT", os.path.expanduser("~/newton_softbody_ds"))
G = 9.81


def lame(E, nu):
    return E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))


def tet_signed_vol(V, T):
    a = V[T[:, 1]] - V[T[:, 0]]; b = V[T[:, 2]] - V[T[:, 0]]; c = V[T[:, 3]] - V[T[:, 0]]
    return np.einsum("ij,ij->i", np.cross(a, b), c) / 6.0


def orient_tets(V, T):
    """Newton wants det([x1-x0,x2-x0,x3-x0]) > 0; swap two indices where negative."""
    T = np.array(T, np.int32).copy(); sv = tet_signed_vol(V, T); neg = sv < 0
    T[neg, 1], T[neg, 2] = T[neg, 2].copy(), T[neg, 1].copy()
    return T


def tetwild(Vs, Fs, edge_length_abs=None, edge_length_fac=0.05, eps=1e-3):
    import pytetwild
    kw = dict(epsilon=eps, quiet=True, num_threads=int(os.environ.get("NSD_TW_THREADS", "8")))
    if edge_length_abs is not None:
        kw["edge_length_abs"] = float(edge_length_abs)
    else:
        kw["edge_length_fac"] = float(edge_length_fac)
    V, T = pytetwild.tetrahedralize(np.asarray(Vs, np.float64), np.asarray(Fs, np.int32), **kw)
    V = np.asarray(V, np.float64); T = orient_tets(V, T)
    used = np.unique(T); remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
    return V[used], remap[T].astype(np.int32)


def surface_tris(T):
    """Boundary faces of a tet mesh, oriented outward (for det>0 tets)."""
    faces = np.concatenate([T[:, [0, 2, 1]], T[:, [0, 1, 3]], T[:, [0, 3, 2]], T[:, [1, 2, 3]]])
    key = np.sort(faces, 1); _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return faces[cnt[inv.ravel()] == 1].astype(np.int32)


def look_at(eye, tgt, up=(0, 0, 1.0)):
    """Camera transform for SensorCamera (-Z forward, +Y up)."""
    eye = np.asarray(eye, float); f = np.asarray(tgt, float) - eye; f /= np.linalg.norm(f)
    upv = np.asarray(up, float)
    if abs(np.dot(f, upv)) > 0.999:
        upv = np.array([0.0, 1.0, 0.0])
    x = np.cross(f, upv); x /= np.linalg.norm(x); y = np.cross(x, f); R = np.stack([x, y, -f], 1)
    q = wp.quat_from_matrix(wp.mat33(*R.flatten().tolist()))
    return wp.transformf(wp.vec3f(*eye), q), R


def gpu_free_mib():
    import subprocess
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.split("\n")[0].split(",")
    return float(o[1]) - float(o[0])


def log_pid(what):
    os.makedirs(ROOT + "/run", exist_ok=True)
    open(ROOT + "/run/pids.txt", "a").write(f"{os.getpid()}\t{time.strftime('%F %T')}\t{what}\n")


def progress(batch, secs, ok, extra=""):
    open(ROOT + "/progress.log", "a").write(f"{time.strftime('%F %T')}\t{batch}\t{secs:.1f}s\t{'PASS' if ok else 'FAIL'}\t{extra}\n")


def freefall_split(zmin0, fps, n_frames, h_switch=0.01, pr=0.001):
    """Analytic free fall from rest until the lowest point is h_switch above contact (z = pr + h_switch).
    Returns the first simulated frame index f0 (frames 0..f0 are analytic) and the fall time t0 = f0/fps."""
    drop = zmin0 - (pr + h_switch)
    t_c = np.sqrt(max(drop, 0.0) * 2 / G)
    f0 = int(np.floor(t_c * fps)); f0 = min(f0, n_frames - 1)
    return f0, f0 / fps


def freefall_prefix(X0, mass_per_world, t0, fps, f0, force_hz=120):
    """analytic frames 0..f0 (positions), momentum and zero forces up to t0 for each world"""
    ts = np.arange(f0 + 1) / fps
    Xp = X0[None] + np.stack([np.zeros_like(ts), np.zeros_like(ts), -0.5 * G * ts ** 2], 1)[:, None, :]
    ns = f0 * force_hz // fps; tf = np.arange(ns + 1) / force_hz
    Pp = np.zeros((ns + 1, len(mass_per_world), 3)); Pp[:, :, 2] = -G * tf[:, None] * np.asarray(mass_per_world)[None]
    return Xp.astype(np.float32), Pp, ns
