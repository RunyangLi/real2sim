import sys, os, json, time, numpy as np
S2 = os.path.expanduser("~/r2s_pokeflex/stage2"); sys.argv = ["s2_runs.py", "none"]; sys.path.insert(0, S2); os.chdir(S2)
import s2_runs as R
A = json.load(open("out/an2c.json")); ch = json.load(open("out/choice2a.json"))
hf = [k for k in ("hf2_g3", "hf2_g0", "hf8_g3", "hf8_g0") if k in A]
nm = min(hf, key=lambda k: abs(A[k]["profile_5080_median_mm"])); ha = 2.0 if nm.startswith("hf2") else 8.0
terms = [(0.3, 0.003), (0.3, 0.3)] if nm.endswith("g3") else [(0.3, 0.003)]
json.dump(dict(case=nm, level="u9", kx=1, mus=[0.3, 0.6], rule="hyperfoam case with the smallest |50-80 mm profile median|"), open("out/choice2c4.json", "w"))
dp = R.drop_problem(); log = R.jload("out/runs2c4.json", []); kA = ch["kA"]
for mu in (0.3, 0.6):
    for dname, i in (("D1", 0), ("D3", 2)):
        cname = f"{dname}_{nm}_m{int(round(mu * 10))}"; st = dict(dp.start[i]); nf = dp.n_frames(i, full=True)
        if os.path.exists(f"out/2c4_{cname}.npz"):
            continue
        ds = R.DS.DropSim(R.V9, R.T9, 0.140, device=R.DEV, tri=R.tri9); dt = min(0.4 * ds.dt_stable(R.E0, R.NU), R.S2V.contact_dt(ds, kA)[0], R.DT9); t0 = time.time()
        r = R.S2V.run_drop_v2(ds, 2 * R.MU0, 0.0, terms, mu, st["c"], st["R"], st["v"], st["w"], nf, z_floor=st["zf"], g_eff=dp.g_eff, kdrag=dp.k, dt=dt, cmode=1, kA=kA,
                              zeta=ch["zeta"], mat=1, hmu=R.MU0, ha=ha, sub_cap=8)
        sec = time.time() - t0; m = ds.masses(); X = r["x"]; Rr = np.zeros((nf, 3, 3)); cc = np.zeros((nf, 3))
        for k in range(nf):
            Rr[k], cc[k] = R.SV.rigid(X[k].astype(float), m, R.V9)
        rc = r["rec"]; on = np.where(rc[:, 12] > 0)[0]; lo = max(int(on[0]) - 200, 0); kpk = min(1 + int(np.argmax(rc[:, 0])) // r["sub"], nf - 1)
        np.savez_compressed(f"out/2c4_{cname}.npz", R=Rr, c=cc, rec_lo=lo, rec=rc[lo:], dts=r["dts"][lo:], sub=r["sub"], dt=r["dt"], M=r["M"], Xpk=X[kpk], kpk=kpk,
                            JF=r["JF"].astype(np.float16), jrun=r["jrun"], V=R.V9, T=R.T9, tri=R.tri9, j0=st["j0"], zf=st["zf"], start_R=st["R"], kA=kA, mu=mu)
        log.append(dict(case=cname, sec=sec, dt=r["dt"], sub=r["sub"], sub_needed_max=int(r["sub_needed_max"]), sub_cap=int(r["sub_cap"]), jmin=float(r["jrun"].min())))
        R.jdump(log, "out/runs2c4.json"); print(log[-1], flush=True)
