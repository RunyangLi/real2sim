"""vbd0 VBD runs on the truth setting of agent0 (read-only use of agent0/scenarios).  python v_run.py MODE TAKE SUB [key=value ...]
MODE bench: first nf frames, prints per-frame solver statistics.  MODE fwd: whole take -> out/vbd_{tag}.npz (F, surface frames, statistics)."""
import os, sys, json, time, numpy as np
HOME = os.path.expanduser("~/r2s_pokeflex"); A0 = HOME + "/vbd0"; AG = HOME + "/agent0"; sys.path.insert(0, A0)
import vr, v_vbd, warp as wp
mode, take, sub = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); kw = dict(a.split("=") for a in sys.argv[4:])
open(A0 + "/run/pids.txt", "a").write(f"{os.getpid()}\t{time.strftime('%Y-%m-%d %H:%M:%S')}\tv_run {' '.join(sys.argv[1:])}\n")
t = json.load(open(AG + "/scenarios/secret/truth.json")); M = np.load(t["mesh_truth"]); V = M["V"].astype(float); T = M["T"]; tri = M["tri"]; s = t["setup"][str(take)]; m1 = t["mat_truth"]
tr = np.load(f"{AG}/scenarios/secret/traj_T{take}.npz"); tips = tr["tips"].astype(float); axes = tr["axes"].astype(float); nf = int(kw.get("nf", len(tips)))
pert = float(kw.get("pert", 0.0)); t0 = np.array(s["t"], float)
if pert > 0:
    rng = np.random.default_rng(int(kw.get("seed", 0))); tips = tips + pert * rng.normal(size=tips.shape); t0 = t0 + pert * rng.normal(size=3)
pb = vr.Problem(V, T, tri, 0.140, np.array(s["R"], float), t0, tips[:nf], axes[:nf], sub=sub, settle=0.2, settle_damp=30.0)
th = dict(sig_eq=m1["hmu"] * (1.0 - m1["g1"]), ep=m1["ha"], H=m1["hh"], s=m1["hs"], g1=m1["g1"], sx=1.0, sz=1.0, rod=0.0, zf=float(s["zf"]))
for k_ in ("sig_eq", "ep", "H", "s", "g1", "sx", "sz", "rod"):
    if k_ in kw:
        th[k_] = float(kw[k_]) if k_ not in ("sig_eq",) else th[k_] * float(kw[k_])                     # sig_eq given as a factor
tol = float(kw.get("tol", 1e-6)); cap = int(kw.get("cap", 5)); tag = kw.get("tag", f"T{take}_s{sub}")
dev = wp.get_preferred_device(); W = v_vbd.WSim(pb, dev); W.mvref = int(kw.get("mvref", 25)); print("device", dev, "nodes", W.n, "tets", W.ne, "colours", W.ncol, [len(c) for c in W.colours], "steps", pb.N, "h", pb.h, flush=True)
t_start = time.time(); r = W.forward(th, tol=tol, max_sweeps=cap, keep=False, log=int(kw.get("log", sub))); wall = time.time() - t_start
F = vr.frame_forces(pb, r["Fs"]); st = r["stats"]; surf = np.unique(tri); Xs = np.array([r["xs"][1 + pb.ns + f * sub][surf] for f in range(nf)], np.float32)
print("wall", round(wall, 1), "s; newton per step mean", st["newton"].mean(), "max", st["newton"].max(), "hist", np.bincount(st["newton"]).tolist(), "matvecs", int(st["mv"].sum()), "factorisations", int(st["fac"].sum()),
      "res max", st["res"].max(), "not converged", int((st["res"] > tol).sum()), "jmin", r["jmin"])
ax = axes[:nf]; print("F axial", np.round((F * ax).sum(1), 2).tolist())
os.makedirs(A0 + "/out", exist_ok=True); np.savez_compressed(f"{A0}/out/vbd_{tag}.npz", F=F, Xs=Xs, sweeps=st["sweeps"], newton=st["newton"], mv=st["mv"], fac=st["fac"], res=st["res"], wall=wall, jmin=r["jmin"], sub=sub, tol=tol, cap=cap, th=json.dumps(th))
