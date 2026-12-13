"""V2' sensitivities of the explicit forward: central differences of replicate means (docs/vbd0_prompt_rev1.md).
A point is spec = dict(V=mesh nodes, p=material dict (sig_eq, ep, H, s, g1), rod=axial stick shift m, dzf=table height offset m). Every forward gets an independent 1e-8 m
input perturbation (seed). Forwards are cached by content (v_common.run_forwards), so a sensitivity is reused whenever (mesh, material, quantity, seeds) repeat.
Quantities: material names (relative step), 'sz' / 'sx' (rest-mesh scale, relative), ('dir', k) with spec['dirs'][k] a node displacement field (step = spec['dir_step'][k], in units of the field),
'rod' (m), 'dzf' (m)."""
import os, json, numpy as np
from v_common import *
AG = HOME + "/agent0"; TR = json.load(open(AG + "/scenarios/secret/truth.json")); MT = dict(TR["mat_truth"]); NAMES = ("sig_eq", "ep", "H", "s", "g1"); TAKES = (1, 2)
SET = json.load(open(A0 + "/out/setting.json")) if os.path.exists(A0 + "/out/setting.json") else dict(var=None, name="baseline")       # numerical setting adopted in V1'
PAR = int(os.environ.get("V_PAR", "2")); CNT = Counter()
TRUE_P = dict(sig_eq=MT["hmu"] * (1 - MT["g1"]), ep=MT["ha"], H=MT["hh"], s=MT["hs"], g1=MT["g1"])


def mat_of(p):
    return dict(MT, hmu=p["sig_eq"] / (1.0 - p["g1"]), ha=p["ep"], hh=p["H"], hs=p["s"], g1=p["g1"], g2=0.0)


def job_of(spec, n, seed):
    s = TR["setup"][str(n)]; j = make_job(n, spec["V"], mat_of(spec["p"]), s["R"], s["t"], f"{AG}/scenarios/secret/traj_T{n}.npz", zf=s["zf"] + spec.get("dzf", 0.0), rod_shift=spec.get("rod", 0.0))
    j["pert"] = 1e-8; j["seed"] = int(seed)
    if SET.get("var"):
        j["var"] = SET["var"]
    return j


def forces(specs, seeds, tag, takes=TAKES):
    """z force of every spec x seed x take -> array [spec][seed] = dict take -> F (frames)."""
    jobs = [job_of(sp, n, sd) for sp in specs for sd in seeds for n in takes]; Z = run_forwards(jobs, tag, CNT, max_par=PAR); out = []; i = 0
    for sp in specs:
        row = []
        for sd in seeds:
            d = {}
            for n in takes:
                z = Z[i]; i += 1
                if int(z["failed"]) >= 0:
                    raise RuntimeError(f"forward failed (frame {int(z['failed'])}) take {n} seed {sd}")
                d[n] = z["F"][:, 2].astype(float)
            row.append(d)
        out.append(row)
    return out


def cat(d, takes=TAKES):
    return np.concatenate([d[n][1:] for n in takes])


def shifted(spec, q, sgn, step):
    sp = dict(spec)
    if q in NAMES:
        sp["p"] = dict(spec["p"]); sp["p"][q] = spec["p"][q] * (1.0 + sgn * step)
    elif q in ("sz", "sx"):
        sc = np.ones(3); sc[2 if q == "sz" else 0] = 1.0 + sgn * step; sp["V"] = spec["V"] * sc
    elif q in ("rod", "dzf"):
        sp[q] = spec.get(q, 0.0) + sgn * step
    elif isinstance(q, (tuple, list)) and q[0] == "dir":
        sp["V"] = spec["V"] + sgn * step * spec["dirs"][int(q[1])]
    else:
        raise KeyError(q)
    return sp


def sens(spec, q, R, step=0.05, tag="sens", takes=TAKES):
    """Central difference of the replicate means. Returns dict: D (derivative per unit of the quantity's step variable: relative change for material / scale, the natural unit otherwise),
    se (standard error per frame), norm, se_norm, snr, half (relative split-half difference; needs R >= 2), R, step."""
    seeds_p = [1000 + r for r in range(R)]; seeds_m = [2000 + r for r in range(R)]
    Fp = forces([shifted(spec, q, +1, step)], seeds_p, f"{tag}:{q}:+", takes)[0]; Fm = forces([shifted(spec, q, -1, step)], seeds_m, f"{tag}:{q}:-", takes)[0]
    P = np.stack([cat(d, takes) for d in Fp]); M = np.stack([cat(d, takes) for d in Fm]); D = (P.mean(0) - M.mean(0)) / (2 * step); out = dict(D=D, R=R, step=step, q=q, norm=float(np.linalg.norm(D)))
    if R >= 2:
        se = np.sqrt((P.var(0, ddof=1) + M.var(0, ddof=1)) / R) / (2 * step); h = R // 2
        Da = (P[:h].mean(0) - M[:h].mean(0)) / (2 * step); Db = (P[h:2 * h].mean(0) - M[h:2 * h].mean(0)) / (2 * step)
        out.update(se=se, se_norm=float(np.linalg.norm(se)), half=float(np.linalg.norm(Da - Db) / max(np.linalg.norm(D), 1e-30))); out["snr"] = out["norm"] / max(out["se_norm"], 1e-30)
    return out


def base(spec, R, tag="base", takes=TAKES):
    """Replicate mean of the forces at the point itself (seeds 3000...), its per-frame standard error and the replicate scatter (jitter)."""
    F = forces([spec], [3000 + r for r in range(R)], tag, takes)[0]; A = np.stack([cat(d, takes) for d in F]); sd = A.std(0, ddof=1) if R >= 2 else np.zeros(A.shape[1])
    return dict(F=A.mean(0), se=sd / np.sqrt(R), jitter=float(np.sqrt((sd ** 2).mean())), runs=A)
