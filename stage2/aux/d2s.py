import sys, os, numpy as np
S2 = os.path.expanduser("~/r2s_pokeflex/stage2"); sys.argv = ["s2_runs.py", "none"]; sys.path.insert(0, S2); os.chdir(S2)
import s2_runs as R
from scipy.spatial.transform import Rotation as Rot
dp = R.drop_problem(); i = 1; st = dp.start[i]; nf = dp.n_frames(i, full=True); ds = R.DS.DropSim(R.V9, R.T9, 0.140, device=R.DEV, tri=R.tri9); m = ds.masses()
piv = np.array([st["c"][0], st["c"][1], st["zf"]])
for tag, ang in (("level", 0.0), ("p05", 0.5), ("m05", -0.5)):
    Q = Rot.from_rotvec([0.0, np.radians(ang), 0.0]).as_matrix()          # floor normal tilted by ang toward -x in the data frame <-> gravity tilted in the floor frame
    c0 = Q @ (st["c"] - piv) + piv; R0 = Q @ st["R"]; v0 = Q @ st["v"]; w0 = Q @ st["w"]; g_ = dp.g_eff * (Q @ np.array([0, 0, -1.0]))
    r = R.S2V.run_drop_v2(ds, R.E0, R.NU, R.TERMS, 0.3, c0, R0, v0, w0, nf, z_floor=st["zf"], g_eff=dp.g_eff, kdrag=dp.k, dt=R.DT9, wc=2e4, gvec=g_)
    X = r["x"]; Rr = np.zeros((nf, 3, 3)); cs = np.zeros((nf, 3))
    for k in range(nf):
        Rr[k], cs[k] = R.SV.rigid(X[k].astype(float), m, R.V9)
    cs = (cs - piv) @ Q + piv; Rr = np.einsum("ji,njk->nik", Q, Rr)
    np.savez_compressed(f"out/d2tilt_{tag}.npz", R=Rr, c=cs, j0=st["j0"], zf=st["zf"], angle_deg=ang); print(tag, "done", flush=True)
