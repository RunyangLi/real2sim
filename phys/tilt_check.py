import sys, json, numpy as np
d = sys.argv[1]; S = json.load(open(d + "/summary.json"))
for n, p in ((3, 5), (6, 5), (7, 4), (1, 3)):
    D = np.load(f"{d}/take_T{n}.npz"); X = D["Xs"].astype(float); f0 = int(D["f0"]); i0, i1 = [q for q in S["takes"][str(n)]["pokes"] if q["poke"] == p][0]["frames"]
    A0 = X[i0 - f0] - X[i0 - f0].mean(0); out = []
    for i in range(i0, i1 + 1):
        B = X[i - f0] - X[i - f0].mean(0); U, _, Vt = np.linalg.svd(B.T @ A0); R = U @ Vt
        out.append((np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))), 1e3 * np.linalg.norm(X[i - f0].mean(0)[:2] - X[i0 - f0].mean(0)[:2]), 1e3 * X[i - f0][:, 2].min()))
    o = np.array(out); k = int(np.argmax(o[:, 0])); print("T%d poke %d: max tilt %.1f deg at frame %d, slide %.1f mm, lowest point %.1f mm; at end tilt %.1f slide %.1f" % (n, p, o[k, 0], i0 + k, o[k, 1], o[k, 2], o[-1, 0], o[-1, 1]))
