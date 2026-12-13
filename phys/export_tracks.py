"""Tracked points from the dataset meshes. Within a run of frames the meshes keep one topology, so a vertex is a tracked
surface point there. For every frame: a reference frame (start of its topology run, not earlier than the start of its
poke) and the positions of M vertices at the reference frame and at the frame, in the simulation frame (m, +Z up).

    python export_tracks.py <take_dir> <take.npz> <out.npz> [M]
"""
import sys, os, glob, numpy as np
from poke_real import load_take, P
from poke_obj import split_by_force
take_dir, take_npz, out = sys.argv[1:4]; M = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
def verts(p): return np.array([l.split()[1:4] for l in open(p) if l.startswith("v ")], np.float64)
objs = sorted(glob.glob(os.path.join(take_dir, "meshes", "*.obj"))); V = [verts(o) for o in objs]; n = len(V)
yfl = V[0][:, 1].min() * 1e-3
def sim(v):
    v = v * 1e-3; v[:, 1] -= yfl; return v @ P.T
seg = np.zeros(n, int)
for i in range(1, n):
    seg[i] = seg[i - 1] if len(V[i]) == len(V[i - 1]) else i
ref = seg.copy()
for i0, i1 in split_by_force(load_take(take_npz)["F"][:, 2]):
    ref[i0 : i1 + 1] = np.maximum(seg[i0 : i1 + 1], i0)
Pref = np.zeros((n, M, 3), np.float32); Pt = np.zeros((n, M, 3), np.float32)
for i in range(n):
    idx = np.random.default_rng(int(seg[i])).choice(len(V[i]), M, replace=len(V[i]) < M)
    Pref[i] = sim(V[ref[i]][idx]); Pt[i] = sim(V[i][idx])
np.savez_compressed(out, ref=ref, seg=seg, Pref=Pref, Pt=Pt)
print("saved", out, "| frames", n, "| topology runs start at (1-based)", (np.unique(seg) + 1).tolist(), "| frames with a usable reference", int((ref < np.arange(n)).sum()))
