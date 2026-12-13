"""joint0 smoke-test runs (GPU). Products: ~/r2s_pokeflex/joint0/out; wall times appended to out/gpu.log.
    python j0_run.py c1        T1 truth twice (single instance)             -> tk_c1a.npz, tk_c1b.npz ; D1 truth twice -> dr_j0_c1a.npz, dr_j0_c1b.npz
    python j0_run.py c2        T1 [truth, z +1 %] in one batch; z +1 % single (reseated) and single without reseating (C5)
    python j0_run.py c3        T1 distorted mesh, truth material (single)
    python j0_run.py c4 PAR    T1 batch of 9: truth + PAR at -5, -2, -1, -0.5, +0.5, +1, +2, +5 %; PAR in gz, gx, sp, hh
    python j0_run.py c4d       D1: z -2 %, z +2 %, g1 -2 %, g1 +2 %
Geometry parameters: gz / gx = scale of the rest nodes along the body axis that is vertical / along world x in the T1 start pose (about the body origin).
sp = sigma_p (hmu, instantaneous), hh = hysteresis H, g1 = fast Prony amplitude with hmu fixed."""
import sys
from j0_common import *
MODE = sys.argv[1]; STEPS = [-0.05, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.05]
DC = [c for c in json.load(open(f"{S5OUT}/dspec_d51a.json"))["cases"] if c["name"] == "g40_cap8"][0]


def glog(line):
    open(f"{OUT}/gpu.log", "a").write(line + "\n"); print(line, flush=True)


def take(tag, Vs, mats, reseat=None, extra=None):
    fn = f"{OUT}/tk_{tag}.npz"
    if os.path.exists(fn):
        return
    r = run_take(s, Vs, mats, reseat); np.savez_compressed(fn, **r, **(extra or {}))
    glog(f"take {tag} | {r['wall']:.0f} s | n_inst {len(Vs)} | failed {r['failed'].tolist()} | madd {float(np.max(r['madd'])):.4f} | {time.strftime('%H:%M')}")


def drop(tag, Vn, c, f=np.ones(3)):
    if os.path.exists(f"{OUT}/dr_j0_{tag}.npz"):
        return
    fn, sec = run_drop(Vn, c, tag, s["H"] * f, s["RAD"], S5.P_EXP[0]); glog(f"drop {tag} | {sec:.0f} s | {time.strftime('%H:%M')}")


s = truth(); V = s["V"]; bax = s["bax"]; m1 = {k: v for k, v in M1.items() if k != "tag"}
if MODE == "c1":
    take("c1a", [V], [m1]); take("c1b", [V], [m1]); drop("c1a", V, DC); drop("c1b", V, DC)
elif MODE == "c2":
    Vz = scaled(V, bax, sz=1.01)
    take("c2_batch", [V, Vz], [m1, m1]); take("c2_z1", [Vz], [m1]); take("c5_z1_noreseat", [Vz], [m1], reseat=[False])
elif MODE == "c3":
    Vd = np.load(f"{OUT}/mesh_dist.npz")["V"]; take("c3_dist", [Vd], [m1])
elif MODE == "c4":
    par = sys.argv[2]; Vs = [V]; mats = [m1]
    for h in STEPS:
        Vs.append(scaled(V, bax, sz=1 + h) if par == "gz" else scaled(V, bax, sx=1 + h) if par == "gx" else V)
        mats.append(dict(m1, hmu=m1["hmu"] * (1 + h)) if par == "sp" else dict(m1, hh=m1["hh"] * (1 + h)) if par == "hh" else m1)
    take(f"c4_{par}", Vs, mats, extra=dict(steps=np.array([0.0] + STEPS), par=par))
elif MODE == "c4d":
    for h in (-0.02, 0.02):
        f = np.ones(3); f[bax["z"]] = 1 + h; drop(f"gz{h:+.2f}", V * f, DC, f); drop(f"g1{h:+.2f}", V, dict(DC, g1=DC["g1"] * (1 + h)))
