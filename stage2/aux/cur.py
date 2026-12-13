import json, gzip, base64, numpy as np
C = json.load(open("/home/lirunyang/r2s_pokeflex/stage2/out/an2c_curves.json")); A = json.load(open("/home/lirunyang/r2s_pokeflex/stage2/out/an2c.json"))
r = lambda a, k=3: np.round(np.asarray(a, float), k).tolist()
out = {}
for nm, cv in C.items():
    out[nm] = dict(dep=r(cv["dep"], 2), Fs=r(cv["Fs"], 2), Fs_raw=r(cv["Fs_raw"], 2), Fm=r(cv["Fmeas_Dhat"], 2), Fm0=r(cv["Fmeas_D0"], 2), ps=r(cv["prof_sim"], 5), pd=r(cv["prof_data"], 5),
                   inv=r(cv["invvol_ml"], 3), jmin=r(cv["jmin_fr"], 3), dtf=r(np.asarray(cv["dt_frames"]) * 1e6, 3), kt=r(np.asarray(cv["kt"]) / 57818.4, 2), c=A[nm]["scale_c"])
s = base64.b64encode(gzip.compress(json.dumps(out, separators=(",", ":")).encode(), 9)).decode()
open("/tmp/cur.b64", "w").write(s); print(len(s))
