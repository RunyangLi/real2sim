"""Stage 4B mesh sensitivity: g4 shape (4A.3 fused fit) with 4.5 mm node spacing within 30 mm of the stick segments of the T1 dev pokes,
growing to 9 mm over 25 mm (stage 1 size field and generator, s1_mesh.variable_mesh). Segment per poke: deepest tip position and stick
axis in the body frame of the fitted data pose of that poke, from 15 mm below the tip to 300 mm up the stick (as stage 1).
    python s4_mesh45.py NAME      poses and tips from out/tk_NAME_T1.npz  ->  out/mesh_g4r45.npz, out/mesh_g4r45.json
"""
import os, sys, json, time, numpy as np
HOME = os.path.expanduser("~/r2s_pokeflex"); OUT = HOME + "/stage4/out"; sys.path[:0] = [HOME + "/stage1", HOME + "/phys"]
import s1_mesh as SM

G = json.load(open(f"{OUT}/geo4a3.json")); H = 0.5e-3 * np.asarray(G["L_mm"], float); RAD = 1e-3 * float(G["r_mm"])
Z = np.load(f"{OUT}/tk_{sys.argv[1]}_T1.npz"); f0 = int(Z["f0"]); runs = Z["runs"]; pnum = list(Z["pnum"]); tips = Z["tips"]; axes = Z["axes"]
segs, pk = [], []
for j in Z["js"]:
    p = int(pnum[j]); i0, i1 = map(int, runs[j]); k = np.arange(i0, i1 + 1) - f0; kd = int(k[np.argmin(tips[k, 2])])
    Rp = np.asarray(Z[f"poseR_p{p}"], float); pp = np.asarray(Z[f"posep_p{p}"], float); ax = axes[kd] * np.sign(axes[kd][2]); ax = ax / np.linalg.norm(ax)
    qb = Rp.T @ (tips[kd] - pp); ab = Rp.T @ ax
    segs.append((qb - 0.015 * ab, qb + 0.30 * ab)); pk.append(dict(poke=p, frame=kd + f0, tip_body_mm=(1e3 * qb).round(1).tolist(), axis_body=ab.round(3).tolist()))
fld = SM.SizeField(segs, 0.030, 0.0045, 0.009, 0.025); t0 = time.time()
V, T, tri, inf = SM.variable_mesh(H, RAD, fld); inf["sec"] = time.time() - t0
Xr = V[T]; vol = np.abs(np.linalg.det(np.transpose(Xr[:, 1:] - Xr[:, :1], (0, 2, 1)))).sum() / 6.0
e = dict(inf, nodes=len(V), tets=len(T), tris=len(tri), volume_L=1e3 * vol, pokes=pk, H_mm=(1e3 * H).tolist(), RAD_mm=1e3 * RAD)
np.savez_compressed(f"{OUT}/mesh_g4r45.npz", V=V, T=T, tri=tri, H=H, RAD=RAD, info=json.dumps(e))
json.dump(e, open(f"{OUT}/mesh_g4r45.json", "w"), indent=1, default=float); print(e)
