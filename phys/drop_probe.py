import sys, glob, numpy as np
for d in sys.argv[1:]:
    fs = sorted(glob.glob(d + "/*/meshes/*.obj")); print("==", d, "frames", len(fs))
    rows = []
    for f in fs:
        V = np.array([l.split()[1:4] for l in open(f) if l.startswith("v ")], float)
        rows.append((len(V), V[:, 1].min(), V[:, 1].mean(), V[:, 1].max() - V[:, 1].min(), V[:, 0].max() - V[:, 0].min(), V[:, 2].max() - V[:, 2].min(), V[:, 0].mean(), V[:, 2].mean()))
    R = np.array(rows)
    print("frame nv ymin ymean yext xext zext xmean zmean (mm)")
    for i, r in enumerate(R):
        print(i + 1, int(r[0]), np.round(r[1:], 1).tolist())
