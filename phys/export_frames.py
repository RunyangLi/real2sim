import sys, os, glob, numpy as np
take, out = sys.argv[1], sys.argv[2]; M = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
P = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
def verts(p): return np.array([l.split()[1:4] for l in open(p) if l.startswith('v ')], np.float64)
objs = sorted(glob.glob(os.path.join(take, 'meshes', '*.obj')))
yfl = verts(objs[0])[:, 1].min() * 1e-3
rng = np.random.default_rng(0); pts = np.zeros((len(objs), M, 3), np.float32)
for i, o in enumerate(objs):
    V = verts(o); V = V[rng.choice(len(V), M, replace=len(V) < M)] * 1e-3; V[:, 1] -= yfl; pts[i] = V @ P.T
np.savez_compressed(out, pts=pts); print('saved', out, pts.shape)
