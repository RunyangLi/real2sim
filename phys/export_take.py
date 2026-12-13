import json, sys, os, glob, io, base64, numpy as np
from scipy.spatial import ConvexHull
take = sys.argv[1]
d = json.load(open(os.path.join(take, 'robot_data.json')))
F = np.array([r['forces'] for r in d], np.float32); WT = np.array([r['T_WT'] for r in d], np.float32)
def verts(p): return np.array([l.split()[1:4] for l in open(p) if l.startswith('v ')], np.float32)
objs = sorted(glob.glob(os.path.join(take, 'meshes', '*.obj')))
V0 = verts(objs[0]); hull = V0[ConvexHull(V0).vertices]
ext = np.array([(lambda V: np.r_[V.min(0), V.max(0), V.mean(0)])(verts(o)) for o in objs], np.float32)
buf = io.BytesIO(); np.savez_compressed(buf, F=F, WT=WT, hull=hull, ext=ext, nv=len(V0))
open(sys.argv[2], "wb").write(buf.getvalue()); print("saved", sys.argv[2], len(buf.getvalue()))
