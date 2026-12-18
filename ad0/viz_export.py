"""Export for the report: every identified result re-simulated over the 4 pokes of take 1 (surface nodes per frame, force per frame), the rod
trajectory, the observed forces, and the run logs. -> out/viz/ and a copy in DEST (a new folder on the user's PC via the Wuying drive mapping)."""
import os, sys, json, time, shutil, glob
import numpy as np
DEST = sys.argv[1] if len(sys.argv) > 1 else ""; sys.argv = sys.argv[:1]
sys.path[:0] = [os.path.expanduser("~/r2s_pokeflex/ad0")]
import ad_real as AR
G, S, Pb = AR.G, AR.S, AR.Pb
AR.opt["re"] = "6e-3"
OUTD = AR.OUT + "/viz"; os.makedirs(OUTD, exist_ok=True); f = open(OUTD + "/export.log", "w"); say = AR.say_to(f)
mesh = AR.real_mesh(); pokes, setup = AR.real_pokes(); E = 159374.0; cfg = AR.real_cfg(mesh, setup, E); th_t = np.array([np.log(cfg["mu"]), cfg["nu"]]); tri = mesh["tri"]
par_t = G.Param(mesh["X0"], mesh["T"], tri); surf = par_t.surf; loc = -np.ones(len(mesh["X0"]), np.int64); loc[surf] = np.arange(len(surf)); tri_s = loc[tri]
Z = {t: np.load(f"{AR.OUT}/{t}.npz") for t in ("C_T1", "C_T1_warm", "A_T1", "A_T1_warm")}
cases = [("truth", mesh["X0"], mesh["X0"], th_t)]
for sc in ("C", "A"):
    z, zw = Z[f"{sc}_T1"], Z[f"{sc}_T1_warm"]; par = G.Param(z["Vstart"], mesh["T"], tri)
    cases += [(f"{sc}_start", z["Vstart"], par.nodes(np.zeros(par.ns)), z["th0"]), (f"{sc}_twostage", z["Vstart"], par.nodes(z["a_pc"]), z["th2"]),
              (f"{sc}_joint_cold", z["Vstart"], par.nodes(z["a_joint"]), z["thj"]), (f"{sc}_joint_warm", z["Vstart"], par.nodes(zw["a_joint"]), zw["thj"])]
for name, V0, X, th in cases:
    t0 = time.time(); fw = S.Sim(dict(mesh, X0=V0), cfg).forward(X, np.asarray(th, float), pokes)
    d = dict(shape=X[surf].astype(np.float32), settle=fw["xs_settle"][surf].astype(np.float32), theta=np.asarray(th, float))
    for p in range(len(pokes)):
        d[f"xs_{p}"] = np.asarray(fw["xs"][p])[:, surf].astype(np.float32); d[f"F_{p}"] = np.asarray(fw["F"][p], float)
    np.savez_compressed(f"{OUTD}/case_{name}.npz", **d); say(f"{name}: mu {np.exp(th[0]):.0f} Pa, nu {th[1]:.3f}; peaks {[round(float(np.max(d[f'F_{p}'])), 2) for p in range(len(pokes))]} N ({time.time() - t0:.0f} s)")
Freal = np.load(AR.HOME + "/vbd0/scenarios/obs.npz")[f"F{AR.TAKE}c"]
com = dict(tri=tri_s, surf=surf, th_true=th_t, E=E, rad=cfg["rad"], re=cfg["re"], len=cfg["len"], zf=cfg["zf"], R0=np.asarray(cfg["R0"]), tp=np.asarray(cfg["tp"]), fps=cfg["fps"],
           sig_F=AR.SIG_F, sig_pc=AR.SIG_PC, mu_true=cfg["mu"], nu_true=cfg["nu"], dt=cfg["dt"], sub=cfg["sub"], eta=cfg["eta"])
for p, pk in enumerate(pokes):
    a, b = pk["frames"]; com[f"tips_{p}"] = pk["tips"]; com[f"axes_{p}"] = pk["axes"]; com[f"Freal_{p}"] = Freal[a:b + 1]; com[f"Fobs_{p}"] = Z["C_T1"][f"F_obs_{p + 1}"]; com[f"frames_{p}"] = np.array([a, b])
np.savez_compressed(f"{OUTD}/common.npz", **com)
for g in ("C_T1.json", "C_T1_warm.json", "A_T1.json", "A_T1_warm.json", "run_C.stdout", "run_A.stdout", "run_C_warm.stdout", "run_A_warm.stdout", "post2.log", "scan_C.log", "diag2*.log", "diag3.log", "diag4.log", "diag5.log", "check.log"):
    for src in glob.glob(f"{AR.OUT}/{g}"):
        shutil.copy(src, OUTD)
say(f"exported {len(cases)} cases to {OUTD}")
if DEST:
    os.makedirs(DEST, exist_ok=True)
    for src in glob.glob(OUTD + "/*"):
        shutil.copy(src, DEST)
    say(f"copied {len(glob.glob(DEST + '/*'))} files to {DEST}")
