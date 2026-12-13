import json, sys, os, glob, numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
take = sys.argv[1]; step = int(sys.argv[2]) if len(sys.argv) > 2 else 6
d = json.load(open(os.path.join(take, 'robot_data.json')))
F = np.array([r['forces'] for r in d]); WT = np.array([r['T_WT'] for r in d]); WE = np.array([r['T_WE'] for r in d]); WB = np.array([r['T_WB'] for r in d])
print('frames', len(d), d[0]['frame'], '..', d[-1]['frame'], '| mesh files', len(os.listdir(os.path.join(take, 'meshes'))), sorted(set(os.path.splitext(f)[1] for f in os.listdir(os.path.join(take, 'meshes')))))
print('T_WT[0]\n', WT[0]); print('T_WE[0]\n', WE[0]); print('T_WB[0]\n', WB[0])
print('|WT-WE| origin dist [mm]', 1e3*np.linalg.norm(WT[0,:3,3]-WE[0,:3,3]), '| WB const?', np.abs(WB-WB[0]).max())
def verts(p):
    return np.array([l.split()[1:4] for l in open(p) if l.startswith('v ')], float)
objs = sorted(glob.glob(os.path.join(take, 'meshes', '*.obj')))
V0 = verts(objs[0]); print('mesh0', os.path.basename(objs[0]), 'nv', len(V0), 'bbox min', V0.min(0), 'max', V0.max(0), 'size', V0.max(0)-V0.min(0))
print(' fr |  tool origin xyz [mm]      | tool z-axis        | force xyz [N]          |F|  | torque xyz        | tip->mesh min dist [mm] | mesh centroid [mm]       | bbox size [mm]')
for i in range(0, len(d), step):
    V = verts(objs[i]) if i < len(objs) else V0
    p = WT[i,:3,3]; dist = np.linalg.norm(V - p, axis=1).min()
    print('%3d | %s | %s | %s %5.2f | %s | %7.1f | %s | %s' % (i+1, 1e3*p, WT[i,:3,2], F[i,:3], np.linalg.norm(F[i,:3]), F[i,3:], 1e3*dist, 1e3*V.mean(0), 1e3*(V.max(0)-V.min(0))))
