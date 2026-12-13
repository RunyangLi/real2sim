"""V2': choose the number of repeats R and test that the sensitivities are usable (sigma_eq, H, height = z scale), at the truth point, T1 and T2.  python v2p_run.py -> out/v2p.json"""
import os, sys, json, time, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "4")
import v_sens as S
from v_common import *
pidlog(os.getpid(), "v2p_run"); V = np.load(S.TR["mesh_truth"])["V"]; spec = dict(V=V, p=dict(S.TRUE_P)); out = dict(setting=S.SET.get("name"), tries=[]); t0 = time.time()
for R in (2, 4, 8):
    res = {q: S.sens(spec, q, R, tag="v2p") for q in ("sig_eq", "H", "sz")}; row = dict(R=R, q={q: dict(norm=r["norm"], se_norm=r["se_norm"], snr=r["snr"], half=r["half"]) for q, r in res.items()}, forwards=S.CNT.n, new=S.CNT.n - S.CNT.cached, wall=time.time() - t0)
    out["tries"].append(row); ok = all(r["se_norm"] <= 0.10 * r["norm"] for r in res.values())
    print(f"R = {R}: " + " | ".join(f"{q}: norm {r['norm']:.2f} se {r['se_norm']:.3f} SNR {r['snr']:.1f} split-half {100 * r['half']:.1f}%" for q, r in res.items()) + f" | s.e. <= 10% for all: {ok} | forwards so far {S.CNT.n - S.CNT.cached} new, {time.time() - t0:.0f} s", flush=True)
    if ok:
        break
out["R"] = R; out["usable"] = bool(all(r["snr"] >= 5.0 and r["half"] <= 0.15 for r in res.values())); out["process_s"] = S.CNT.gpu_s; out["wall_s"] = time.time() - t0
out["one_set_forwards"] = 2 * R * len(S.TAKES); jdump(out, A0 + "/out/v2p.json"); print("R", R, "usable", out["usable"], "| one sensitivity = ", out["one_set_forwards"], "forwards | process s", round(S.CNT.gpu_s), "wall", round(time.time() - t0))
