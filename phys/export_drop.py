"""Compact export of dropping takes: area-uniform surface samples and per-frame summaries (mesh units: mm, +Y up)."""
import sys, glob, hashlib, numpy as np
from poke_obj import read_obj
N = 400
out = sys.argv[1]; res = {}
for ti, d in enumerate(sys.argv[2:]):
    fs = sorted(glob.glob(d + "/*/meshes/*.obj")); rng = np.random.default_rng(ti)
    P = np.zeros((len(fs), N, 3), np.int16); S = np.zeros((len(fs), 16)); H = []
    for j, f in enumerate(fs):
        V, F = read_obj(f); V = np.asarray(V, float); F = np.asarray(F, int)
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        n = np.cross(b - a, c - a); ar = 0.5 * np.linalg.norm(n, axis=1)
        k = rng.choice(len(F), N, p=ar / ar.sum()); u = rng.random((N, 2)); m = u.sum(1) > 1; u[m] = 1 - u[m]
        p = a[k] + u[:, :1] * (b[k] - a[k]) + u[:, 1:] * (c[k] - a[k]); P[j] = np.round(p / 0.05).astype(np.int16)
        sv = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0; vol = sv.sum(); cv = (sv[:, None] * (a + b + c) / 4.0).sum(0) / vol
        ca = (ar[:, None] * (a + b + c) / 3.0).sum(0) / ar.sum()
        e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [0, 2]]]), 1); _, cnt = np.unique(e, axis=0, return_counts=True)
        y = V[:, 1]
        S[j] = [len(V), len(F), vol, ar.sum(), *cv, *ca, int((cnt == 1).sum()), y.min(), np.percentile(y, 0.5), np.percentile(y, 2), y.max(), np.percentile(y, 99.5)]
        H.append(hashlib.md5(F.tobytes()).hexdigest()[:8])
    res["pts%d" % ti] = P; res["sum%d" % ti] = S; res["hash%d" % ti] = np.array(H)
    print(d.split("/")[-1], "frames", len(fs), "closed frames", int((S[:, 10] == 0).sum()), "vol l", np.round(S[[0, len(fs) // 2, -1], 2] / 1e6, 2), flush=True)
np.savez_compressed(out, **res)
