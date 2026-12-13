"""vbd0 explicit-FEM forward process (GPU), copy of agent0/a0_fwd.py with an optional input perturbation (job keys pert, seed):
tips and the start translation get independent normal perturbations of standard deviation pert (m). python v_fwd_exp.py JOB.json
Read-only use of stage code: s5_runs (mesh topology g5, UniSim, mat_lists) and s4_var.run_poke_v4, called unchanged with the baseline numerical settings."""
import os, sys, json, time, numpy as np
job = json.load(open(sys.argv[1])); HOME = os.path.expanduser("~/r2s_pokeflex")
_argv = sys.argv; sys.argv = ["s5_runs.py", "none"]; sys.path[:0] = [HOME + "/stage5"]
import s5_runs as S5
sys.argv = _argv
R4 = S5.R4; R = S5.R; US = R4.US
V0, T, tri, H, RAD = S5.mesh("g5"); V = np.load(job["V"]); assert V.shape == V0.shape
tr = np.load(job["traj"]); axes = tr["axes"].astype(float); tips = tr["tips"].astype(float) + job["rod_shift"] * axes; nf = len(tips)
R0 = np.array(job["R"]); t0 = np.array(job["t"]); zf = job["zf"]
if job.get("pert", 0.0) > 0:
    rg = np.random.default_rng(int(job["seed"])); tips = tips + rg.normal(0.0, job["pert"], tips.shape); t0 = t0 + rg.normal(0.0, job["pert"], 3)
X0 = V @ R0.T + t0; X0[:, 2] += zf - X0[:, 2].min()
sim = US.UniSim(V, T, 0.140, device=R.DEV, tri=tri); L = R4.mat_lists([job["mat"]]); R4.S4V.MUB[0] = 0.0; t_start = time.time()
var = job.get("var", {}); S4V = R4.S4V                                                               # V1' variants (absent: the baseline call, unchanged)
if var.get("module"):                                                                                 # a copy of the variant module kept in vbd0/ (e.g. smooth hysteresis reset)
    import importlib.util
    spec = importlib.util.spec_from_file_location("v_s4var_copy", var["module"]); S4V = importlib.util.module_from_spec(spec); spec.loader.exec_module(S4V); S4V.MUB[0] = 0.0
kw = dict(V1=V, n_inst=1, mat=1 if var.get("prec") == "f64" else 2, hmu=L["hmu"], ha=L["ha"], gterms=L["gterms"], taus=R4.TAUS, kA=R4.KA, zeta=R4.ZETA, settle=0.2, anchors=None, z_floor=zf,
          dt_target=0.0 if var.get("ms") == "off" else R4.DT_T, law=L["law"], eta=L["eta"], dd=L["dd"], et=L["et"], hh=L["hh"], hs=L["hs"], rf=0.0)
if var.get("ms") == "off":
    kw["sub_cap"] = int(var.get("sub_cap", 64))
if var.get("segments"):                                                                               # every poke on its own, from the rest state at the start pose
    F = np.zeros((nf, 3)); fail = -1; jm = 1e9; madd = 0.0; rr = None
    for a, b in var["segments"]:
        rr = S4V.run_poke_v4(sim, X0, tips[a:b + 1], axes[a:b + 1], win=(1, b - a), n_run=b - a + 1, **kw); F[a + 1:b + 1] = rr["F"][0][1:]
        fail = max(fail, int(rr["failed"][0])); jm = min(jm, float(rr["jrun"].min())); madd = max(madd, float(np.nanmax(rr["madd_frac"])))
    np.savez_compressed(job["out"], F=F, Xs=np.zeros((1, 1, 3), np.float32), Rb=np.zeros((1, 3, 3)), cb=np.zeros((1, 3)), failed=fail, madd=madd, wall=time.time() - t_start, sub=rr["sub"], dt=rr["dt"], jmin=jm,
                        vol=float(sim.vol.sum()), take=job["take"], sub_needed_max=float(rr["sub_needed_max"]))
    print("done", job["take"], round(time.time() - t_start, 1), "s failed", fail); sys.exit(0)
r = S4V.run_poke_v4(sim, X0, tips, axes, win=(1, nf - 1), n_run=nf, **kw)
surf = np.unique(tri); Xs = np.concatenate([X0[surf][None], r["Xw"][:, surf]]).astype(np.float32)
np.savez_compressed(job["out"], F=r["F"][0], Xs=Xs, Rb=r["R"][0], cb=r["c"][0], failed=int(r["failed"][0]), madd=float(np.nanmax(r["madd_frac"])), wall=time.time() - t_start,
                    sub=r["sub"], dt=r["dt"], jmin=float(r["jrun"].min()), vol=float(sim.vol.sum()), take=job["take"], sub_needed_max=float(r["sub_needed_max"]), sub_mean=float(np.mean(r["sub_f"][1:])))
print("done", job["take"], round(time.time() - t_start, 1), "s failed", int(r["failed"][0]))
