"""vbd0 F0: scenario files for M / F / A (scenarios A and C only, user decision). Truth and observations come from the explicit FEM (baseline numerical setting).
  public.json   identification side: start poses, table height, stick trajectories (as recorded), material priors (= agent0 scenario starts), constants, noise levels
  obs.npz       T1, T2 z force: clean = mean of the 8 V0 reference runs; noisy = clean + N(0, 0.122 N), seed 1
  holdout/obs_T3.npz   T3 z force: mean of 2 truth runs (seeds 3000, 3001) + N(0, 0.122 N), seed 3; read only by fl.t3_check
  secret/truth.json    truth material and mesh (read only by f_score.py)
python f_setup.py"""
import os, json, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "4")
from v_common import *
pidlog(os.getpid(), "f_setup"); AG = HOME + "/agent0/scenarios/secret"; t = json.load(open(AG + "/truth.json")); MT = dict(t["mat_truth"]); SIGF = 0.122
for d in ("scenarios/holdout", "scenarios/secret"):
    os.makedirs(f"{A0}/{d}", exist_ok=True)
ref = np.load(A0 + "/out/v0_ref.npz"); floor = {n: float(np.sqrt((ref[f"Fstd_T{n}"][1:] ** 2).mean())) for n in (1, 2)}; nf = {n: len(ref[f"Fmean_T{n}"]) - 1 for n in (1, 2)}
pool = float(np.sqrt(sum(floor[n] ** 2 * nf[n] for n in (1, 2)) / sum(nf.values()))); floor["3"] = pool
sig = {str(n): float(np.sqrt(SIGF ** 2 + floor[n] ** 2)) for n in (1, 2)}; sig["3"] = float(np.sqrt(SIGF ** 2 + pool ** 2))
const = {k: v for k, v in MT.items() if k not in ("hmu", "ha", "hh", "hs", "g1", "g2")}
pub = dict(setup={n: dict(R=t["setup"][n]["R"], t=t["setup"][n]["t"], zf=t["setup"][n]["zf"], runs=t["setup"][n]["runs"], nf=t["setup"][n]["nf"], traj=f"{AG}/traj_T{n}.npz") for n in ("1", "2", "3")},
           mat_init={sc: t["mat_init"][sc] for sc in ("A", "C")}, mat_const=const, sig_F=SIGF, floor={str(k): v for k, v in floor.items()}, floor_pooled=pool, sig=sig, takes_fit=[1, 2], takes_holdout=[3],
           note="start pose, table height and stick trajectory are the identification side's known inputs (as in agent0); traj path points to agent0's copy so cached forwards stay valid")
jdump(pub, A0 + "/scenarios/public.json")
rng = np.random.default_rng(1); clean = {n: ref[f"Fmean_T{n}"].astype(float) for n in (1, 2)}; noisy = {n: clean[n] + SIGF * rng.normal(size=clean[n].shape) for n in (1, 2)}
np.savez(A0 + "/scenarios/obs.npz", F1=noisy[1], F2=noisy[2], F1c=clean[1], F2c=clean[2])
import fl
np.save(A0 + "/scenarios/tri.npy", np.load(t["mesh_truth"])["tri"])                                   # surface topology (same for every mesh of g5)
fl.PUB = pub; V = np.load(t["mesh_truth"])["V"]; p = dict(sig_eq=MT["hmu"] * (1 - MT["g1"]), ep=MT["ha"], H=MT["hh"], s=MT["hs"], g1=MT["g1"]); pt = dict(V=V, p=p)
F = fl.runs([(pt, [3000, 3001])], (3,), "f_setup:T3truth")[0][3]; F3c = F.mean(0); F3 = F3c + SIGF * np.random.default_rng(3).normal(size=F3c.shape)
np.savez(A0 + "/scenarios/holdout/obs_T3.npz", F3=F3, F3c=F3c, sig3=sig["3"], jitter=float(np.sqrt((F.std(0, ddof=1)[1:] ** 2).mean())))
jdump(dict(mat_truth=MT, p_truth=p, mesh_truth=t["mesh_truth"], rod_shift_m=0.0, time_offset_s=0.0, table_offset_m=0.0, note="scenarios A, C: no embedded alignment errors (B, D, E, F not run by user decision)"), A0 + "/scenarios/secret/truth.json")
print("floor", floor, "sig", sig, "T3 frames", len(F3c), "T3 peak", round(float(F3c.max()), 2), "forwards", fl.CNT.n, "new", fl.CNT.n - fl.CNT.cached)
