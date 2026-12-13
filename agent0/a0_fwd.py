"""agent0 forward process (GPU): one take, one instance, continuous, no anchoring. python a0_fwd.py JOB.json
Read-only use of stage code: s5_runs (mesh topology g5, UniSim, mat_lists) and s4_var.run_poke_v4, called unchanged with the baseline numerical settings."""
import os, sys, json, time, numpy as np
job = json.load(open(sys.argv[1])); HOME = os.path.expanduser("~/r2s_pokeflex")
_argv = sys.argv; sys.argv = ["s5_runs.py", "none"]; sys.path[:0] = [HOME + "/stage5"]
import s5_runs as S5
sys.argv = _argv
R4 = S5.R4; R = S5.R; US = R4.US
V0, T, tri, H, RAD = S5.mesh("g5"); V = np.load(job["V"]); assert V.shape == V0.shape
tr = np.load(job["traj"]); axes = tr["axes"].astype(float); tips = tr["tips"].astype(float) + job["rod_shift"] * axes; nf = len(tips)
R0 = np.array(job["R"]); t0 = np.array(job["t"]); zf = job["zf"]; X0 = V @ R0.T + t0; X0[:, 2] += zf - X0[:, 2].min()
sim = US.UniSim(V, T, 0.140, device=R.DEV, tri=tri); L = R4.mat_lists([job["mat"]]); R4.S4V.MUB[0] = 0.0; t_start = time.time()
r = R4.S4V.run_poke_v4(sim, X0, tips, axes, V1=V, n_inst=1, mat=2, hmu=L["hmu"], ha=L["ha"], gterms=L["gterms"], taus=R4.TAUS, kA=R4.KA, zeta=R4.ZETA, settle=0.2, anchors=None,
                       win=(1, nf - 1), n_run=nf, z_floor=zf, dt_target=R4.DT_T, law=L["law"], eta=L["eta"], dd=L["dd"], et=L["et"], hh=L["hh"], hs=L["hs"], rf=0.0)
surf = np.unique(tri); Xs = np.concatenate([X0[surf][None], r["Xw"][:, surf]]).astype(np.float32)
np.savez_compressed(job["out"], F=r["F"][0], Xs=Xs, Rb=r["R"][0], cb=r["c"][0], failed=int(r["failed"][0]), madd=float(np.nanmax(r["madd_frac"])), wall=time.time() - t_start,
                    sub=r["sub"], dt=r["dt"], jmin=float(r["jrun"].min()), vol=float(sim.vol.sum()), take=job["take"])
print("done", job["take"], round(time.time() - t_start, 1), "s failed", int(r["failed"][0]))
