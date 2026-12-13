"""vbd0 V0 (explicit FEM, existing solver): reference solution, noise floor, combination test. python v0_run.py
Truth setting of agent0 (mesh g5, material M1, start poses and stick trajectories from agent0/scenarios/secret - truth side only).
-> out/v0_ref.npz (per take: F of the 8 perturbed runs, mean, std, mean surface), out/v0.json (noise floor, combination table, verdict)."""
import os, json, numpy as np
from v_common import *
pidlog(os.getpid(), "v0_run"); AG = HOME + "/agent0"; t = json.load(open(AG + "/scenarios/secret/truth.json")); V = np.load(t["mesh_truth"])["V"]; M1 = dict(t["mat_truth"]); os.makedirs(A0 + "/out", exist_ok=True)
def job(n, mat, seed=None):
    s = t["setup"][str(n)]; j = make_job(n, V, mat, s["R"], s["t"], f"{AG}/scenarios/secret/traj_T{n}.npz", zf=s["zf"])
    if seed is not None:
        j["pert"] = 1e-8; j["seed"] = int(seed)
    return j
cnt = Counter(); jobs = [job(n, M1, 100 * n + k) for n in (1, 2) for k in range(8)]; Z = run_forwards(jobs, "v0:ref", cnt); out = {}; nfl = {}
for i, n in enumerate((1, 2)):
    F = np.stack([z["F"][:, 2] for z in Z[8 * i:8 * i + 8]]); X = np.stack([z["Xs"].astype(float) for z in Z[8 * i:8 * i + 8]]); mu = F.mean(0); sd = F.std(0, ddof=1); con = mu > 1.0
    out[f"F_T{n}"] = F; out[f"Fmean_T{n}"] = mu; out[f"Fstd_T{n}"] = sd; out[f"Xmean_T{n}"] = X.mean(0).astype(np.float32); out[f"Xstd_T{n}"] = np.sqrt(((X - X.mean(0)) ** 2).sum(-1).sum(0) / 7).astype(np.float32)
    nfl[n] = dict(rms_all=float(np.sqrt((sd ** 2).mean())), rms_contact=float(np.sqrt((sd[con] ** 2).mean())), max=float(sd.max()), median=float(np.median(sd)), frames=int(len(sd)), contact_frames=int(con.sum()),
                  surf_std_rms_mm=float(1e3 * np.sqrt((out[f"Xstd_T{n}"] ** 2).mean())), each_vs_mean_rms=[float(np.sqrt(((f - mu) ** 2).mean())) for f in F])
np.savez_compressed(A0 + "/out/v0_ref.npz", **out); floor = nfl[1]["rms_all"]
seq = 6379.79 * 0.6; var = [("const", g1, 1.0) for g1 in (0.2, 0.3, 0.5, 0.6)] + [("shift", 0.4, f) for f in (0.95, 1.05, 0.90, 1.10)]; mats = [dict(M1, g1=g1, hmu=f * seq / (1.0 - g1)) for _, g1, f in var]
Zc = run_forwards([job(1, m) for m in mats], "v0:combo", cnt); mu1 = out["Fmean_T1"]; rows = []
for (kind, g1, f), m, z in zip(var, mats, Zc):
    d = z["F"][:, 2] - mu1; rows.append(dict(kind=kind, g1=g1, seq_factor=f, hmu=m["hmu"], force_rms_N=float(np.sqrt((d ** 2).mean())), ratio_to_floor=float(np.sqrt((d ** 2).mean()) / floor), peak_diff_N=float(np.abs(d).max())))
ok_const = all(r["ratio_to_floor"] <= 1.5 for r in rows if r["kind"] == "const"); ok_shift = all(r["ratio_to_floor"] >= 3.0 for r in rows if r["seq_factor"] in (0.90, 1.10))
jdump(dict(noise_floor=nfl, floor_used_N=floor, floor_definition="T1: rms over all frames of the per-frame standard deviation of F_z across the 8 perturbed runs", combo=rows, const_ok=ok_const, shift10_ok=ok_shift,
           drop_fast_branch=bool(ok_const and ok_shift), forwards=cnt.n, gpu_s=cnt.gpu_s), A0 + "/out/v0.json")
print("floor", nfl); [print(r) for r in rows]; print("drop fast branch:", ok_const and ok_shift)
