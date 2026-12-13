"""Stage 5 analyses on archived runs (CPU). Products: ~/r2s_pokeflex/stage5/out
    python s5_an.py arch5 NAME TAKE [TAKE ...]   per-poke records of out/tk_NAME_T{n}.npz (stage 4 metrics, s4_an.pm4) + numerics -> out/arch5_NAME.json
    python s5_an.py table5a NAME:LEVEL ...       5A.1: metrics of pokes 1-3 of T1 per mesh level and material at c = 1 (stage 4 stress scales),
                                                 convergence on poke 3 against the pre-registered ranges -> out/an5_table5a.json
The stage 4 analysis module is imported unchanged (its MODE is 'arch4' with no run names, so nothing runs); only its mesh lookup is redirected
to stage5/out first. T6 and T7 are never read here.
"""
import os, sys, json, numpy as np
HOME = os.path.expanduser("~/r2s_pokeflex"); S5 = HOME + "/stage5"; OUT = S5 + "/out"; S4 = HOME + "/stage4"; OUT4 = S4 + "/out"
MODE = sys.argv[1] if len(sys.argv) > 1 else "none"
_argv = sys.argv; sys.argv = ["s4_an.py", "arch4"]; sys.path[:0] = [S5, S4]
import s4_an as A4
sys.argv = _argv
A3 = A4.A3; A2 = A4.A2; jdump = A4.jdump
TOL = dict(peak_pct=5.0, slope=0.06, dent_mm=1.0, rmsL=1.0)                                            # 5A convergence ranges (pre-registered)
SHRINK = 0.7


def mesh_obs(key):
    if key not in A4.MESHES:
        fn = f"{OUT}/mesh_{key}.npz" if os.path.exists(f"{OUT}/mesh_{key}.npz") else f"{OUT4}/mesh_{key}.npz"
        M = np.load(fn); A4.MESHES[key] = (M["V"], M["T"], A2.observe_mesh(M["V"], M["tri"]))
    return A4.MESHES[key]


A4.mesh_obs = mesh_obs
_rbox0 = A4.DD.rbox_sdf; _ring0 = A3.ring_fraction; _G4 = (A4.RF, A4.POSES); GEO = ["g4"]


def use_geo(p):
    """Depth (top height) and dent-validity outline for a run on the g5 shape (mesh P != 2): the fused-fit poses and edge of out/geo5.json,
    p-norm rounded box (first-order distance, as s5_runs.sbox_sdf) and its p-norm top outline. p = 2: the stage 4 (g4) definitions."""
    if p == 2.0:
        A4.DD.rbox_sdf = _rbox0; A3.ring_fraction = _ring0; A4.RF, A4.POSES = _G4; GEO[0] = "g4"; return
    G5 = json.load(open(f"{OUT}/geo5.json")); A4.RF = 1e-3 * float(G5["r_mm"]); A4.POSES = G5["poses"]; GEO[0] = "g5"

    def sdf(q, h, r):
        q = np.atleast_2d(q); a = np.abs(q) - (h - r); m = np.maximum(a, 0.0); n = (m ** p).sum(1) ** (1.0 / p); f = n + np.minimum(a.max(1), 0.0) - r
        g = np.ones(len(q)); k = n > 0; g[k] = np.sqrt((m[k] ** (2 * (p - 1))).sum(1)) / n[k] ** (p - 1); return f / np.maximum(g, 1e-12)

    def ring(xy, Rp, pp, H, RAD):
        vert = int(np.argmax(np.abs(Rp[2, :]))); hz = [k for k in range(3) if k != vert]; g_ = np.linspace(-0.08, 0.08, 321)
        X, Y = np.meshgrid(g_, g_); r_ = np.hypot(X, Y); m = (r_ >= 0.05) & (r_ < 0.08)
        P = np.c_[X[m] + xy[0], Y[m] + xy[1], np.full(m.sum(), pp[2])]; q = (P - pp) @ Rp
        a = np.maximum(np.abs(q[:, hz]) - (np.asarray(H)[hz] - RAD), 0.0); ins = (np.abs(q[:, hz]) <= np.asarray(H)[hz]).all(1) & (((a ** p).sum(1)) ** (1.0 / p) <= RAD)
        return float(ins.mean())
    A4.DD.rbox_sdf = sdf; A3.ring_fraction = ring


def arch5(fn):
    Z = np.load(fn); key = str(Z["mesh"]); mf = f"{OUT}/mesh_{key}.npz" if os.path.exists(f"{OUT}/mesh_{key}.npz") else f"{OUT4}/mesh_{key}.npz"
    M = np.load(mf); use_geo(float(M["P"]) if "P" in M.files else 2.0)
    out = A4.arch4(fn); fnn = fn.replace(".npz", "_num.npz"); N = np.load(fnn) if os.path.exists(fnn) else None
    for o in out:
        o["dt_us"] = 1e6 * float(np.atleast_1d(Z["dt"])[0]); o["sub"] = int(np.atleast_1d(Z["sub"])[0]); o["mesh"] = str(Z["mesh"]); o["geo"] = GEO[0]
        if N is not None:
            o["sub_needed_max"] = float(np.max(N["sub_needed_max"])) if N["sub_needed_max"].size else None
    return out


def rec_metrics(o):
    f = A3.fmet(o, 1.0)
    return dict(poke=o["poke"], peak=float(o["Fs0"].max()), peak_meas=float(o["Fm"].max()), slope=f["slope_sim"], slope_meas=f["slope_meas"], rmsL=f["rms_load"],
                rmsU=f["rms_unload"], sep=f["sep_sim"], sep_meas=f["sep_meas"], dent=o["prof"], dent_valid=o["dent_valid"], rings=np.round(o["prof_rings_mm"][:16], 2).tolist(),
                jmin=o["jmin"], inv_ml=o["inv_ml"], tilt=o["tilt_max_deg"], ke_ie=o.get("ke_ie_max"), madd=o["madd_max"], dt_us=o["dt_us"], D_sim=o["D_sim"], D_meas=o["D_meas"],
                valid=bool(o["inv_ml"] <= 17.0 and o["tilt_max_deg"] <= 20.0))


if MODE == "arch5":
    name = sys.argv[2]; A = []
    for n in map(int, sys.argv[3:]):
        fn = f"{OUT}/tk_{name}_T{n}.npz"
        if os.path.exists(fn):
            A += arch5(fn); print(name, n, len(A), flush=True)
    jdump(A, f"{OUT}/arch5_{name}.json")

elif MODE == "table5a":
    levs = [a.split(":") for a in sys.argv[2:]]; res = dict(levels=[l for _, l in levs], tol=TOL, shrink=SHRINK, rows={}, conv={})
    for name, lev in levs:
        A = json.load(open(f"{OUT}/arch5_{name}.json"))
        for o in A:
            if o.get("failed"):
                res["rows"].setdefault(o["tag"], {}).setdefault(lev, []).append(dict(poke=o["poke"], failed=True, fail_frame=o["fail_frame"])); continue
            for k in ("dep", "Fs0", "Fm", "prof_rings_mm"):
                o[k] = np.asarray(o[k], float)
            res["rows"].setdefault(o["tag"], {}).setdefault(lev, []).append(rec_metrics(o))
    for tag, byl in res["rows"].items():
        L = [l for l in res["levels"] if l in byl and any(r["poke"] == 3 and not r.get("failed") for r in byl[l])]
        p3 = {l: next(r for r in byl[l] if r["poke"] == 3) for l in L}
        if len(L) < 2:
            res["conv"][tag] = dict(levels=L, note="fewer than two levels with poke 3"); continue
        fin = p3[L[-1]]

        def dif(a, b):
            return dict(peak_pct=100 * abs(b["peak"] - a["peak"]) / b["peak"], slope=abs(b["slope"] - a["slope"]), dent_mm=abs(b["dent"] - a["dent"]), rmsL=abs(b["rmsL"] - a["rmsL"]))
        succ = [dif(p3[a], p3[b]) for a, b in zip(L[:-1], L[1:])]; to_fin = {l: dif(p3[l], fin) for l in L[:-1]}
        last_ok = {k: succ[-1][k] <= TOL[k] for k in TOL}
        shrink_ok = {k: all(succ[i + 1][k] <= SHRINK * succ[i][k] for i in range(len(succ) - 1)) for k in TOL} if len(succ) >= 2 else None
        within = [l for l in L[:-1] if all(to_fin[l][k] <= TOL[k] for k in TOL)]
        conv = bool(all(last_ok.values()) and (shrink_ok is None or all(shrink_ok.values())))
        res["conv"][tag] = dict(levels=L, successive=succ, to_finest=to_fin, last_pair_ok=last_ok, shrink_ok=shrink_ok, converged=conv,
                                working=(within[0] if within else L[-1]) if conv else None)
        print(tag, "conv", conv, "| succ", [{k: round(v, 3) for k, v in s.items()} for s in succ], "| working", res["conv"][tag]["working"], flush=True)
    jdump(res, f"{OUT}/an5_table5a.json")
