"""Post-analysis of out/{C,A}_T1: shape error after rigid alignment (overall and near the fitted pokes, the poke region taken from the rod tip at
first contact, before the die slides), material errors, force errors. CPU only. -> out/post.log / post.json"""
import os, sys, json
import numpy as np
sys.path[:0] = [os.path.expanduser("~/r2s_pokeflex/ad0")]
import ad_real as AR
G = AR.G
f = open(f"{AR.OUT}/post.log", "w"); say = AR.say_to(f)
mesh = AR.real_mesh(); pokes, setup = AR.real_pokes(); Vt = mesh["X0"]; tri = mesh["tri"]; cfg = AR.real_cfg(mesh, setup, 159374.0)
R0 = np.asarray(cfg["R0"], float); tp = np.asarray(cfg["tp"], float); out = {}
for sc in ("C", "A"):
    z = np.load(f"{AR.OUT}/{sc}_T1.npz"); res = json.load(open(f"{AR.OUT}/{sc}_T1.json")); par = G.Param(z["Vstart"], mesh["T"], tri); S0 = Vt[par.surf]
    near = np.zeros(par.ns, bool); fc = []
    for i in (0, 1, 2):
        F = z[f"F_obs_{i + 1}"]; k = int(np.argmax(F > 0.1 * F.max())); fc.append(k); cb = (pokes[i]["tips"][k] - tp) @ R0; near |= np.linalg.norm(S0 - cb, axis=1) < 0.025
    say(f"== {sc}: first-contact frames {fc}; {int(near.sum())} of {par.ns} true surface nodes within 25 mm of the three contact points")
    rows = {}
    for name, a in (("start", np.zeros(par.ns)), ("point cloud only / two-stage", z["a_pc"]), ("joint", z["a_joint"])):
        Xa = AR.kabsch(par.nodes(a), Vt, par.surf); c = G.correspond(Xa, tri, S0); e = G.pc_residual(Xa, tri, S0, c)
        rows[name] = dict(rms_mm=1e3 * float(np.sqrt((e ** 2).mean())), near_mm=1e3 * float(np.sqrt((e[near] ** 2).mean())), max_mm=1e3 * float(np.abs(e).max()))
        say(f"   {name:30s}: shape error after rigid alignment rms {rows[name]['rms_mm']:.3f} mm, near the pokes {rows[name]['near_mm']:.3f} mm, max {rows[name]['max_mm']:.3f} mm")
    for s in res["scores"]:
        say(f"   [{s['tag']:16s}] mu {s['mu_err_pct']:+7.2f} %, nu {s['nu']:.3f}; force rms fit {s['force_rms_fit']:.3f} N, held-out {s['force_rms_hold']:.3f} N ({s['force_rms_hold'] / AR.SIG_F:.2f} x noise)")
    out[sc] = dict(first_contact=fc, n_near=int(near.sum()), shape=rows, scores=res["scores"])
json.dump(out, open(f"{AR.OUT}/post.json", "w"), indent=1, default=float)
