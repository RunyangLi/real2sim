"""joint0: distorted tetrahedral mesh = g5 9 mm mesh + the 'groundtruth -> deformed' displacement field of the foam-dice GLB pair, interpolated to the g5 nodes.
    python j0_mesh.py ZIPDIR     ZIPDIR holds groundtruth/foam-dice.glb, deformed/foam-dice.glb  ->  out/mesh_dist.npz, out/B.json
GLB frame (Y up, metres, base at y = 0) -> g5 body frame: GLB y = the body axis that is vertical in the T1 start pose, GLB x = the body axis along world x,
right-handed; the GLB bounding box of the groundtruth is mapped per axis onto the g5 lengths and the displacement is scaled by the same factors.
Field: affine fit of the GLB vertex displacements + global thin-plate-spline interpolation of the remainder from 4000 welded surface vertices."""
import sys, json, struct, numpy as np
from scipy.interpolate import RBFInterpolator
from j0_common import *


def glb(fn):
    b = open(fn, "rb").read(); n = struct.unpack("<I", b[12:16])[0]; j = json.loads(b[20:20 + n]); bin0 = 20 + n + 8; p = j["meshes"][0]["primitives"][0]
    ac = j["accessors"][p["attributes"]["POSITION"]]; bv = j["bufferViews"][ac["bufferView"]]; st = bv.get("byteStride", 12)
    raw = np.frombuffer(b, np.uint8, bv["byteLength"], bin0 + bv.get("byteOffset", 0))
    P = np.lib.stride_tricks.as_strided(raw[ac.get("byteOffset", 0):], (ac["count"], 12), (st, 1)).copy().view("<f4").reshape(-1, 3).astype(float)
    ia = j["accessors"][p["indices"]]; ib = j["bufferViews"][ia["bufferView"]]; dt = {5123: "<u2", 5125: "<u4"}[ia["componentType"]]
    I = np.frombuffer(b, dt, ia["count"], bin0 + ib.get("byteOffset", 0) + ia.get("byteOffset", 0)).reshape(-1, 3).astype(int); return P, I


def tetvol(V, T):
    X = V[T]; return np.linalg.det(np.transpose(X[:, 1:] - X[:, :1], (0, 2, 1))) / 6.0


def kabsch(A, B):
    """Rigid motion (R, t) minimising |A R^T + t - B|."""
    ca, cb = A.mean(0), B.mean(0); U, _, Vt = np.linalg.svd((B - cb).T @ (A - ca)); Rm = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt; return Rm, cb - ca @ Rm.T


def stats(u):
    n = np.linalg.norm(u, axis=1); return dict(rms_mm=1e3 * float(np.sqrt((n ** 2).mean())), max_mm=1e3 * float(n.max()))


zd = sys.argv[1]; s = truth(); V, T, tri, H = s["V"], s["T"], s["tri"], s["H"]; bax = s["bax"]; surf = np.unique(tri); inner = np.setdiff1d(np.arange(len(V)), surf)
Pg, Ig = glb(f"{zd}/groundtruth/foam-dice.glb"); Pd, Id = glb(f"{zd}/deformed/foam-dice.glb"); assert (Ig == Id).all()
_, iu = np.unique(Pg.round(6), axis=0, return_index=True); Pg, Ug = Pg[iu], (Pd - Pg)[iu]
E = np.zeros((3, 3)); E[0, bax["x"]] = bax["sx"]; E[2, bax["z"]] = bax["sz"]; E[1] = np.cross(E[2], E[0])                 # rows: placement axes x, y, z in body coordinates
G2W = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])                                                                # GLB (x, y, z) -> z-up (x, -z, y)
cen = 0.5 * (Pg.min(0) + Pg.max(0)); span = Pg.max(0) - Pg.min(0); Lw = 2.0 * np.abs(E) @ H; fw = (np.abs(G2W) @ span) / Lw     # GLB span / g5 length, per placement axis
Qg = ((Pg - cen) @ G2W.T) / fw; Dg = (Ug @ G2W.T) / fw                                                                 # GLB vertices and displacements in the placement frame, g5 size
A = np.c_[Qg, np.ones(len(Qg))]; Xa = np.linalg.lstsq(A, Dg, rcond=None)[0]; res = Dg - A @ Xa
rng = np.random.default_rng(0); perm = rng.permutation(len(Qg)); itr, ite = perm[:4000], perm[8000:11000]
rbf = RBFInterpolator(Qg[itr], res[itr], kernel="thin_plate_spline", degree=1)
hold = rbf(Qg[ite]) - res[ite]
Wn = V @ E.T; Uw = np.c_[Wn, np.ones(len(Wn))] @ Xa + rbf(Wn); U = Uw @ E; Vd = V + U
v0, v1 = tetvol(V, T), tetvol(Vd, T); alt0, alt1 = S3V.tet_altitudes(V, T), S3V.tet_altitudes(Vd, T)
ed = np.sort(np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], 1); _, cnt = np.unique(ed, axis=0, return_counts=True)
Rk, tk = kabsch(V, Vd); Ur = Vd - (V @ Rk.T + tk)
B = dict(glb=dict(verts_welded=len(Pg), span_mm=(1e3 * span).tolist(), g5_L_placement_mm=(1e3 * Lw).tolist(), scale_glb_over_g5=fw.tolist(), disp=stats(Ug),
                  affine_linear=Xa[:3].T.tolist(), affine_residual=stats(res), holdout_interp_error=stats(hold), body_axes=bax),
         B1=dict(nodes=len(V), tets=len(T), tris=len(tri), same_topology=True, min_vol_ratio=float((v1 / v0).min()), max_vol_ratio=float((v1 / v0).max()), inverted=int((v1 <= 0).sum()),
                 min_alt_mm_truth=1e3 * float(alt0.min()), min_alt_mm_dist=1e3 * float(alt1.min()), min_alt_rel_dist=float(alt1.min() / 0.009),
                 watertight=bool((cnt == 2).all()), euler=int(len(surf) - len(cnt) + len(tri))),
         B2=dict(all=stats(U), surface=stats(U[surf]), interior=stats(U[inner]), mean_mm=(1e3 * U.mean(0)).tolist(),
                 rigid_removed=dict(all=stats(Ur), surface=stats(Ur[surf]), interior=stats(Ur[inner]), rot_deg=float(np.degrees(np.arccos(np.clip((np.trace(Rk) - 1) / 2, -1, 1))))),
                 vol_L_truth=1e3 * float(v0.sum()), vol_L_dist=1e3 * float(v1.sum()), vol_change=float(v1.sum() / v0.sum() - 1),
                 bbox_body_mm_truth=(1e3 * (V.max(0) - V.min(0))).tolist(), bbox_body_mm_dist=(1e3 * (Vd.max(0) - Vd.min(0))).tolist(),
                 bbox_change=((Vd.max(0) - Vd.min(0)) / (V.max(0) - V.min(0)) - 1).tolist(), density_truth=0.140 / float(v0.sum()), density_dist=0.140 / float(v1.sum())))
# B3: projections of the nodal displacement field (all nodes, equal weights)
tot = ((U - U.mean(0)) ** 2).sum(); lv = {}
def level(name, basis_cols):
    r = np.zeros_like(U)
    for a in range(3):
        Bm = basis_cols(a); r[:, a] = U[:, a] - Bm @ np.linalg.lstsq(Bm, U[:, a], rcond=None)[0]
    lv[name] = dict(var_explained=float(1 - (r ** 2).sum() / tot), residual_all=stats(r), residual_surface=stats(r[surf]), dof=int(sum(basis_cols(a).shape[1] for a in range(3))))
one = np.ones((len(V), 1)); level("a_scale3", lambda a: np.c_[V[:, a:a + 1], one]); level("b_affine", lambda a: np.c_[V, one])
tn = (V - V.min(0)) / (V.max(0) - V.min(0)); bern = lambda t: np.stack([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3], 1)
bx, by, bz = bern(tn[:, 0]), bern(tn[:, 1]), bern(tn[:, 2]); FF = np.einsum("ni,nj,nk->nijk", bx, by, bz).reshape(len(V), 64); level("c_ffd4", lambda a: FF)
B["B3"] = lv; jdump(B, f"{OUT}/B.json")
np.savez_compressed(f"{OUT}/mesh_dist.npz", V=Vd, T=T, tri=tri, V_truth=V, U=U, H=H, RAD=s["RAD"], P=S5.P_EXP[0], E=E, info=json.dumps(B, default=float))
print(json.dumps(B, indent=1, default=float))
