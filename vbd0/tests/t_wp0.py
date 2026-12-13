import numpy as np, warp as wp
wp.config.quiet = True
@wp.kernel
def k(F: wp.array(dtype=wp.mat33d), U: wp.array(dtype=wp.mat33d), s: wp.array(dtype=wp.vec3d), V: wp.array(dtype=wp.mat33d)):
    i = wp.tid(); u = wp.mat33d(); v = wp.mat33d(); sg = wp.vec3d(); wp.svd3(F[i], u, sg, v); U[i] = u; s[i] = sg; V[i] = v
rng = np.random.default_rng(0); n = 2000; F = np.eye(3) + 0.5 * rng.normal(size=(n, 3, 3)); F[:5] = np.eye(3); F[5:10] = np.diag([1, 1, 0.5]); F[10:20] *= np.array([1, 1, -1])
Fa = wp.array(F, dtype=wp.mat33d); U = wp.zeros(n, dtype=wp.mat33d); s = wp.zeros(n, dtype=wp.vec3d); V = wp.zeros(n, dtype=wp.mat33d); wp.launch(k, dim=n, inputs=[Fa, U, s, V])
U, s, V = U.numpy(), s.numpy(), V.numpy(); rec = np.einsum("eik,ek,ejk->eij", U, s, V)
print("recon err", np.abs(rec - F).max(), "orth", np.abs(np.einsum("eki,ekj->eij", U, U) - np.eye(3)).max(), "detU", np.unique(np.round(np.linalg.det(U))), "detV", np.unique(np.round(np.linalg.det(V))))
neg = np.linalg.det(F) < 0; print("neg det:", neg.sum(), "min s sign neg count", (s.min(1) < 0).sum(), "s neg where det>0", (s[~neg].min(1) < 0).sum(), "neg is smallest |s|", (np.argmin(s[neg], 1) == np.argmin(np.abs(s[neg]), 1)).mean())
print("sorted desc frac", (np.diff(s, axis=1) <= 1e-12).all(1).mean())
import warp.optim.linear as L; print([x for x in dir(L) if not x.startswith("_")])
