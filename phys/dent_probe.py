import json, sys, os, glob, numpy as np
take = sys.argv[1]; f0, f1 = int(sys.argv[2]), int(sys.argv[3])
d = json.load(open(os.path.join(take, 'robot_data.json')))
tip = np.array([r['T_WT'] for r in d])[:, :3, 3] * 1e3
def verts(p): return np.array([l.split()[1:4] for l in open(p) if l.startswith('v ')], float)
objs = sorted(glob.glob(os.path.join(take, 'meshes', '*.obj')))
V0 = verts(objs[0]); ytop = V0[:, 1].max()
print('rest top y', round(ytop, 1), '| columns: frame, tip depth below rest top, then for rings r=0-8, 8-14, 14-22, 22-35, 35-60 mm around the tip axis: lowest / mean surface drop of TOP-facing mesh points (mm), n')
for i in range(f0 - 1, f1):
    V = verts(objs[i]); r = np.hypot(V[:, 0] - tip[i, 0], V[:, 2] - tip[i, 2]); top = V[:, 1] > ytop - 110
    s = '%3d %6.1f |' % (i + 1, ytop - tip[i, 1])
    for a, b in ((0, 8), (8, 14), (14, 22), (22, 35), (35, 60)):
        m = top & (r >= a) & (r < b)
        s += (' %5.1f/%5.1f n%-3d|' % ((ytop - V[m, 1]).max(), (ytop - V[m, 1]).mean(), m.sum())) if m.any() else '    -/    - n0  |'
    print(s)
