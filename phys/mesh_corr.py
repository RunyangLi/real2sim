"""Do the per-frame dataset meshes keep vertex correspondence? Segments of equal vertex count, face equality, per-vertex motion."""
import sys, glob, numpy as np
files = sorted(glob.glob(sys.argv[1] + "/meshes/*.obj"))
def read(f):
    V, F = [], []
    for line in open(f):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            F.append([int(t.split("/")[0]) for t in line.split()[1:4]])
    return np.array(V), np.array(F)
prev = None; seg = []; out = []
for i, f in enumerate(files):
    V, F = read(f)
    if prev is not None and len(V) == len(prev[0]):
        same_f = bool(F.shape == prev[1].shape and (F == prev[1]).all()); d = np.linalg.norm(V - prev[0], axis=1)
        out.append((i + 1, len(V), same_f, float(np.median(d)), float(np.percentile(d, 99)), float(d.max())))
    else:
        out.append((i + 1, len(V), None, np.nan, np.nan, np.nan)); seg.append(i + 1)
    prev = (V, F)
print("frames", len(files), "| segment starts (1-based frames where the vertex count changes):", seg)
print("frame nv same_faces median|dv| p99|dv| max|dv|  (mm, to previous frame)")
for o in out:
    if o[0] <= 12 or o[0] % 10 == 0 or o[2] is None or (o[2] is False):
        print(o[0], o[1], o[2], np.round(o[3:], 2).tolist())
n_same = sum(1 for o in out if o[2]); n_diff = sum(1 for o in out if o[2] is False)
print("consecutive pairs with same count:", n_same + n_diff, "| identical faces:", n_same, "| different faces:", n_diff)
