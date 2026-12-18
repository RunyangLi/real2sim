"""Mesh sanity for g5: tet volumes, unused / duplicate nodes, surface triangles, zero vertex normals, edge manifoldness."""
import os, sys
import numpy as np
HOME = os.path.expanduser("~/r2s_pokeflex"); AD = HOME + "/ad0"
sys.argv = ["s5_runs.py", "none"]; sys.path[:0] = [HOME + "/stage5"]
import s5_runs as S5
sys.path[:0] = [AD]
import ad_geom as G
V, T, tri, H, RAD = S5.mesh("g5"); V = np.asarray(V, float); T = np.asarray(T, np.int64); tri = np.asarray(tri, np.int64)
Xt = V[T]; vol = np.linalg.det(np.transpose(Xt[:, 1:] - Xt[:, :1], (0, 2, 1))) / 6
print("nodes", len(V), "tets", len(T), "vol<0", int((vol < 0).sum()), "vol>0", int((vol > 0).sum()), "|vol| min/med", np.abs(vol).min(), np.median(np.abs(vol)))
if (vol < 0).all():
    T = T[:, [0, 2, 1, 3]]
used = np.unique(T); print("unused nodes", len(V) - len(used), "dup nodes", len(V) - len(np.unique(np.round(V, 10), axis=0)))
tri2, surf = G.surface(V, T); print("given tri", len(tri), "nodes", len(np.unique(tri)), "| from tets", len(tri2), "nodes", len(surf))
n = np.cross(V[tri2[:, 1]] - V[tri2[:, 0]], V[tri2[:, 2]] - V[tri2[:, 0]]); A = 0.5 * np.linalg.norm(n, axis=1)
print("tri area min/med", A.min(), np.median(A), "zero-area tris", int((A < 1e-14).sum()))
N = np.zeros_like(V)
for k in range(3):
    np.add.at(N, tri2[:, k], n)
nn = np.linalg.norm(N[surf], axis=1); bad = surf[nn < 1e-12 * np.median(nn)]; print("zero-normal surface nodes", len(bad), "min |N|/med", nn.min() / np.median(nn))
for b in bad[:8]:
    inc = np.where((tri2 == b).any(1))[0]; print("  node", b, V[b].round(5), "incident tris", len(inc), "areas", A[inc].round(10)[:6], "in given tri:", bool((tri == b).any()))
e = np.sort(np.concatenate([tri2[:, [0, 1]], tri2[:, [1, 2]], tri2[:, [2, 0]]]), 1); u, c = np.unique(e, axis=0, return_counts=True)
print("surface edges", len(u), "non-manifold (count != 2)", int((c != 2).sum()))
deg = np.bincount(T.ravel(), minlength=len(V)); print("nodes with tet degree 1..3:", [int((deg == k).sum()) for k in (1, 2, 3)])
