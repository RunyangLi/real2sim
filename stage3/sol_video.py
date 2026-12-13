"""Video data: T1 poke 3 (frames 67-95, 0-based; the stage 3 regression window) on (a) the sol model as built (12-04 run: attempt-011
glb, 5 mm box tets, linear elastic E 37 kPa, nu 0.1, poke_real settings) and (b) the stage 3 final model (out/reg_final_g1_0.4.npz).
Saves the nodes near the stick-axis section and the tets among them, per frame, plus forces and the measured section. Changes no file
outside stage3/out."""
import sys, os, time, numpy as np
PH = os.path.expanduser("~/r2s_pokeflex/phys"); sys.path.insert(0, PH)
import poke_real as PR, poke_sim as PS
import warp as wp
GLB = os.path.expanduser("~/r2s_pokeflex/runs/FoamDice/run-20261204T221429Z-2cd80e8c/attempts/attempt-011/object.glb")
tk = PR.load_take(f"{PH}/takes/FoamDice_T1.npz"); pts = np.load(f"{PH}/takes/FoamDice_T1_frames.npz")["pts"]
Z = np.load("out/reg_final_g1_0.4.npz"); f0 = int(Z["f0"]); i0, i1 = int(Z["i0"]), int(Z["i1"]); w0, w1 = int(Z["win"][0]), int(Z["win"][1])
tip = tk["tip"][i0 : i1 + 1]; y0 = float(tip[:, 1].mean())
Fm = tk["F"][i0 : i1 + 1] - tk["F"][max(i0 - 4, 0) : i0 + 2].mean(0)
hull = PR.place_model(GLB, tk["hull"]); V, T, info = PR.box_mesh_from_hull(hull, 0.005)
vol = PS.TetElastic(V, T).vol.sum(); rho = 0.140 / vol; z_top = V[:, 2].max(); fixed = V[:, 2] < 1e-6
print(f"sol mesh {len(V)} nodes {len(T)} tets box {np.round(1e3*info['ext'],1)} mm, frames {i0}-{i1}", flush=True)
t0 = time.time()
r = PS.simulate_poke(V, T, 37000.0, 0.1, tip, 0.010, fixed, density=rho, substeps=20, iters=30, settle_frames=3, friction=0.5, device="cuda:0",
                     rod_shape="cylinder", keep=np.arange(len(V)), verbose=False)
print(f"sol sim {time.time()-t0:.0f} s, Fz(E37):", np.round(r["force"][:, 2], 1).tolist(), flush=True)

def pack(X, Tt):
    """Nodes of every tet that the stick-axis plane cuts at some time (plane y = tip y, at each frame and 4 points between frames)."""
    ys = np.interp(np.arange(0, len(tip) - 1 + 1e-9, 0.2), np.arange(len(tip)), tip[:, 1]); keep = np.zeros(len(Tt), bool)
    for k, yy in enumerate(ys):
        d = X[min(int(round(k / 5)), len(X) - 1)][Tt][:, :, 1] - yy; keep |= (d.min(1) < 0.003) & (d.max(1) > -0.003)
    sel = np.unique(Tt[keep]); mp = -np.ones(int(Tt.max()) + 1, int); mp[sel] = np.arange(len(sel))
    return np.round(X[:, sel] * 1e4).astype(np.int16), mp[Tt[keep]].astype(np.int32)

sx, st = pack(np.asarray(r["x"]), T)
Xw = Z["Xw"]; cx, ct = pack(Xw, Z["T"])
DX, DZ, DN = [], [], []
for j in range(len(tip)):
    D = pts[i0 + j]; m = np.abs(D[:, 1] - tip[j, 1]) < 0.004; DX.append(D[m, 0]); DZ.append(D[m, 2]); DN.append(int(m.sum()))
q = lambda v: np.round(np.concatenate(v) * 1e4).astype(np.int16)
np.savez_compressed("out/vid_sol_vs_now.npz", sol_x=sx, sol_t=st, sol_F=r["force"].astype(np.float32), now_x=cx, now_t=ct, now_F=Z["F"][w0 : w1 + 1].astype(np.float32),
                    tip=tip.astype(np.float32), Fm=Fm.astype(np.float32), dx=q(DX), dz=q(DZ), dn=np.array(DN), y0=y0, i0=i0, sol_box=info["ext"], cand=str(Z["cand"]))
print("sol nodes/tets", sx.shape, st.shape, "| now nodes/tets", cx.shape, ct.shape, "| now Fz:", np.round(Z["F"][w0 : w1 + 1, 2], 1).tolist(), flush=True)
