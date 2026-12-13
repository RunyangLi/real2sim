"""Stage 3 analysis (CPU). Products in ~/r2s_pokeflex/stage3/out.
    python s3_an.py 3a        3A: every acceleration variant against the stage 2 references (T1 poke 3, stage 2 metric code) -> an3a.json
    python s3_an.py seg V     3A: poke segments against the continuous run of variant V -> an_seg.json
Metric definitions are those of stage 2 (s2_an.poke_metrics, measured force aligned with D_hat, simulated force scaled to the measured peak
for rms and separation depth; peak = raw simulated peak).
"""
import os, sys, json, numpy as np
S3 = os.path.expanduser("~/r2s_pokeflex/stage3"); OUT = S3 + "/out"; S2 = os.path.expanduser("~/r2s_pokeflex/stage2")
MODE = sys.argv[1]
_argv = sys.argv; sys.argv = ["s2_an.py", "none"]; sys.path[:0] = [S3, S2]
import s2_an as A2
sys.argv = _argv
TOL = dict(peak_rel=0.015, profile_mm=0.5, slope=0.03, sep_mm=1.0, rms_N=0.5)


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


def jload(path, default):
    return json.load(open(path)) if os.path.exists(path) else default


def ke_ie(Z, i0, i1, f0):
    """Kinetic / elastic energy (last substep of each frame) over the loading frames of the poke: simulated force above 2 N up to its peak."""
    if "erec" not in Z:
        return None
    E = Z["erec"]; Fz = Z["F"][:, 2]; k = np.arange(i0 - f0, i1 - f0 + 1); kp = k[int(np.argmax(Fz[k]))]
    L = [j for j in k if j <= kp and Fz[j] > 2.0]
    r = E[L, 1] / np.maximum(E[L, 0], 1e-30)
    return dict(max=float(r.max()), mean=float(r.mean()), frames=len(L), ie_peak_J=float(E[kp, 0]), ke_peak_J=float(E[kp, 1]))


def short(o):
    d = o["Dhat"]
    return dict(peak=o["peak_sim_N"], c=o["scale_c"], profile=o["profile_5080_median_mm"], slope_sim=d["slope_ratio_sim"], slope_diff=d["slope_ratio_diff"],
                sep_sim=d["sep_depth_sim_mm"], sep_diff=d["sep_depth_diff_mm"], rms_load=d["rms_load_N"], rms_unload=d["rms_unload_N"], jmin=o["jmin_substep"],
                inv_ml=o["inv_vol_max_ml"], vr=o.get("under_stick_r10", {}).get("volume_ratio", np.nan), lam_min=o.get("under_stick_r10", {}).get("lam_min", np.nan))


def compare(a, r):
    """Differences variant - reference and the pass flags of the pre-registered tolerances."""
    d = dict(peak_rel=a["peak"] / r["peak"] - 1.0, profile_mm=a["profile"] - r["profile"], slope=a["slope_sim"] - r["slope_sim"],
             sep_mm=a["sep_sim"] - r["sep_sim"], rms_load_N=a["rms_load"] - r["rms_load"], rms_unload_N=a["rms_unload"] - r["rms_unload"])
    ok = dict(peak=abs(d["peak_rel"]) <= TOL["peak_rel"], profile=abs(d["profile_mm"]) <= TOL["profile_mm"], slope=abs(d["slope"]) <= TOL["slope"],
              sep=bool(np.isfinite(d["sep_mm"]) and abs(d["sep_mm"]) <= TOL["sep_mm"]), rms_load=abs(d["rms_load_N"]) <= TOL["rms_N"],
              rms_unload=abs(d["rms_unload_N"]) <= TOL["rms_N"])
    d["all_ok"] = bool(all(ok.values())); d["ok"] = ok
    return d


if MODE == "3a":
    runs2 = {e["case"]: e for e in json.load(open(f"{S2}/out/runs_foam.json"))}
    runs3 = jload(f"{OUT}/runs_3a.json", [])
    res = dict(tol=TOL, ref={}, var={}); cur = {}
    for cs in ("hf8_g3", "hf8_g0"):
        cv = {}; o = A2.poke_metrics(f"{S2}/out/foam_{cs}.npz", scale=True, curves=cv); res["ref"][cs] = dict(short(o), wall_s=runs2[f"foam_{cs}"]["sec"])
        cur[f"ref_{cs}"] = dict(dep=cv["dep"], Fs_raw=cv["Fs_raw"], Fm=cv["Fmeas_Dhat"])
    for e in runs3:
        v, cs = e["variant"], e["case"]; fn = f"{OUT}/3a_{v}_{cs}.npz"
        if not os.path.exists(fn):
            continue
        cv = {}; o = A2.poke_metrics(fn, scale=True, curves=cv); s = short(o); Z = np.load(fn)
        ke = ke_ie(Z, int(Z["i0"]), int(Z["i1"]), int(Z["f0"])); w0, w1 = map(int, Z["win"])
        s.update(wall_s=e["wall_s"], nsub=e["nsub"], speedup=res["ref"][cs]["wall_s"] / e["wall_s"], ke_ie=ke, method=e["method"],
                 madd_max_run=float(Z["madd_frac"].max()), madd_max_poke=float(Z["madd_frac"][w0:w1 + 1].max()))
        s["diff"] = compare(s, res["ref"][cs]); res["var"].setdefault(v, {})[cs] = s; cur[f"{v}_{cs}"] = dict(Fs_raw=cv["Fs_raw"])
        print(f"{v} {cs}: x{s['speedup']:.1f} ke/ie {ke['max']:.4f} madd {s['madd_max_poke']:.4f} | dpk {100 * s['diff']['peak_rel']:+.2f}% dprof {s['diff']['profile_mm']:+.2f} "
              f"dslope {s['diff']['slope']:+.3f} dsep {s['diff']['sep_mm']:+.2f} drmsL {s['diff']['rms_load_N']:+.2f} drmsU {s['diff']['rms_unload_N']:+.2f} | ok {s['diff']['all_ok']}", flush=True)
    for v, d in res["var"].items():
        if len(d) == 2:
            d["pass"] = bool(all(d[c]["diff"]["all_ok"] for c in d) and min(d[c]["speedup"] for c in d) >= 5.0 and max(d[c]["ke_ie"]["max"] for c in d) < 0.02)
    jdump(res, f"{OUT}/an3a.json"); jdump(cur, f"{OUT}/an3a_curves.json")
    print({v: d.get("pass") for v, d in res["var"].items()})

# ======================================================================================================================== 3B / 3C helpers
PH = os.path.expanduser("~/r2s_pokeflex/phys")
M9 = np.load(f"{PH}/takes/dice_mesh_u9.npz"); V9, T9, TRI9 = M9["V"], M9["T"], M9["tri"]
VOL9 = np.linalg.det(V9[T9[:, 1:]] - V9[T9[:, :1]]) / 6.0
OBS = A2.observe_mesh(V9, TRI9)
DHAT, FPS, THR = A2.DHAT, A2.FPS, A2.THR
RING_MIN = 0.90                                                                                     # dent validity: annulus area fraction inside the top outline
MU0 = 28909.2; G1 = 0.3
DEV = (1, 2, 3, 4, 5, 8)


def ring_fraction(xy, Rp, pp, H, RAD):
    """Area fraction of the 50-80 mm annulus around the deepest tip position (world xy) that lies inside the outline of the dice top
    (rounded square of the mesh half sizes and edge radius, in the frame of the fitted data pose of the poke)."""
    vert = int(np.argmax(np.abs(Rp[2, :]))); hz = [k for k in range(3) if k != vert]; g = np.linspace(-0.08, 0.08, 321)
    X, Y = np.meshgrid(g, g); r = np.hypot(X, Y); m = (r >= 0.05) & (r < 0.08)
    P = np.c_[X[m] + xy[0], Y[m] + xy[1], np.full(m.sum(), pp[2])]; q = (P - pp) @ Rp
    a = np.abs(q[:, hz[0]]); b = np.abs(q[:, hz[1]]); Ha, Hb = H[hz[0]], H[hz[1]]
    ins = (a <= Ha) & (b <= Hb) & (np.hypot(np.clip(a - (Ha - RAD), 0, None), np.clip(b - (Hb - RAD), 0, None)) <= RAD)
    return float(ins.mean())


def pm3(n, D):
    """Per-poke record (stage 2 definitions, D_hat alignment): depth axis, raw simulated and measured force, deepest-frame index, dent profile
    difference, inversion and compaction under the stick, KE / IE on loading, ring fraction. D: arrays of one instance."""
    tk, pts = A2.take(n); Fraw = tk["F"][:, 2]; nfa = len(Fraw)
    f0, i0, i1 = int(D["f0"]), int(D["i0"]), int(D["i1"]); tips = D["tips"]; axes = D["axes"]; fr = np.arange(i0, i1 + 1); z = tips[fr - f0, 2]
    kd = int(np.argmin(z)); kdi = i0 + kd; xy = tips[kdi - f0, :2]
    rr = np.hypot(pts[i0][:, 0] - xy[0], pts[i0][:, 1] - xy[1]); s_rest = np.percentile(pts[i0][rr < 0.015, 2], 90)
    dep = 1e3 * (s_rest - z); pre = tk["F"][max(i0 - 3, 0):i0 + 2, 2].mean()
    Fs0 = D["F"][fr - f0, 2]; Fm = np.interp(fr - DHAT * FPS, np.arange(nfa), Fraw) - pre
    X = np.asarray(D["Xkd"], float); pd = A2.ringstats(pts[kdi], xy); ps = A2.ringstats(OBS(X, kdi), xy); dprof = ps[:, :2] - pd[:, :2]
    o = dict(take=n, i0=i0, i1=i1, kd=kd, dep=dep, Fs0=Fs0, Fm=Fm, prof=float(1e3 * np.nanmedian(dprof[A2.m5080, 0])), prof_rings_mm=1e3 * dprof[:, 0],
             jmin=float(np.min(D["jmin_fr"])), inv_ml=float(1e6 * np.max(D["invvol_fr"])))
    tp = tips[kdi - f0]; ax = axes[kdi - f0]; cc = X[T9].mean(1); h = (cc - tp) @ ax; rad = np.linalg.norm((cc - tp) - np.outer(h, ax), axis=1)
    sel = (rad <= 0.010) & (h <= 0.0) & (h >= -0.010)
    if sel.any():
        lam, J, vv = A2.stretches(V9, T9, X, sel); o.update(vr=float((J * vv).sum() / vv.sum()), lam_min=float(lam[:, 0].min()))
    if "erec" in D:
        E = D["erec"]; k = fr - f0; kp = k[int(np.argmax(Fs0))]; L = [j for j in k if j <= kp and D["F"][j, 2] > 2.0]
        o["ke_ie_max"] = float((E[L, 1] / np.maximum(E[L, 0], 1e-30)).max()) if L else np.nan
    if "pose_R" in D:
        o["ringfrac"] = ring_fraction(xy, np.asarray(D["pose_R"]), np.asarray(D["pose_p"]), np.asarray(D["H"], float), float(D["RAD"]))
        o["dent_valid"] = bool(o["ringfrac"] >= RING_MIN)
    return o


def cross_rule(dep, F):
    """Separation depth (1.5 N crossing on unloading); no crossing in the window -> depth of the last window frame (pre-registered)."""
    x = A2.crossing_down(dep, F, THR)
    return float(x) if np.isfinite(x) else float(dep[-1])


def shifted_meas(o, s_a):
    """3B(a): measured depth axis moved by +s_a mm; measured force at the simulated depth d read on the same branch at d - s_a."""
    dep, Fm, kd = o["dep"], o["Fm"], o["kd"]
    if s_a == 0.0:
        return Fm
    L = np.arange(len(dep)) <= kd; out = Fm.copy()
    for m in (L, ~L):
        d, f = dep[m], Fm[m]; srt = np.argsort(d); out[m] = np.interp(d - s_a, d[srt], f[srt], left=0.0)
    return out


def fmet(o, c, s_a=0.0):
    dep, Fs0, kd = o["dep"], o["Fs0"], o["kd"]; Fm = shifted_meas(o, s_a); Fs = c * Fs0; L = np.arange(len(dep)) <= kd
    rl = float(np.sqrt(np.mean((Fs - Fm)[L] ** 2))); ru = float(np.sqrt(np.mean((Fs - Fm)[~L] ** 2)))
    ss = A2.slope_ratio(dep[L], Fs0[L]); sm = A2.slope_ratio(dep[L] + s_a, o["Fm"][L])
    sep_s = cross_rule(dep[kd:], Fs[kd:]); sep_m = cross_rule(dep[kd:], o["Fm"][kd:]) + s_a
    return dict(rms_load=rl, rms_unload=ru, slope_sim=ss, slope_meas=sm, dslope=ss - sm, sep_sim=sep_s, sep_meas=sep_m, dsep=sep_s - sep_m,
                peak_ratio=float(Fs.max() / o["Fm"].max()))


def jp(o, c, s_a=0.0):
    f = fmet(o, c, s_a); J = (f["rms_load"] / 5) ** 2 + (f["rms_unload"] / 5) ** 2 + (f["dslope"] / 0.3) ** 2 + (f["dsep"] / 15) ** 2
    if o.get("dent_valid"):
        J += (o["prof"] / 3) ** 2
    return J, f


def ls_scale(recs, s_a=0.0):
    num = sum(float(np.dot(o["Fs0"], shifted_meas(o, s_a))) for o in recs); den = sum(float(np.dot(o["Fs0"], o["Fs0"])) for o in recs)
    return num / den


def full_record(fn, k=None):
    """Instance record from a save_inst npz (3A / segment / 3B runs)."""
    Z = np.load(fn); D = {kk: Z[kk] for kk in ("F", "f0", "i0", "i1", "tips", "axes", "erec") if kk in Z}
    w0 = int(Z["win"][0]); fr = np.arange(int(Z["i0"]), int(Z["i1"]) + 1); kdi = int(Z["i0"]) + int(np.argmin(Z["tips"][fr - int(Z["f0"]), 2]))
    D["Xkd"] = Z["Xw"][kdi - int(Z["f0"]) - w0]; JF = Z["JF"]; D["jmin_fr"] = JF.min(1); D["invvol_fr"] = (VOL9[None] * (JF < 0)).sum(1)
    return D


if MODE == "seg":
    v = sys.argv[2]; res = {}
    for cs in ("hf8_g3", "hf8_g0"):
        a = short(A2.poke_metrics(f"{OUT}/3a_{v}_{cs}.npz", scale=True)); b = short(A2.poke_metrics(f"{OUT}/seg_{v}_{cs}.npz", scale=True))
        res[cs] = dict(cont=a, seg=b, diff=compare(b, a))
        print(cs, {k: round(x, 4) for k, x in res[cs]["diff"].items() if k not in ("ok",)}, flush=True)
    res["pass"] = bool(all(res[c]["diff"]["all_ok"] for c in ("hf8_g3", "hf8_g0"))); print("segments pass:", res["pass"])
    jdump(res, f"{OUT}/an_seg_{v}.json")

elif MODE == "3b":
    v = sys.argv[2]; res = dict(rule="slope-ratio difference <= 0.3 for both g2 at some s under (a) or (b)", rows=[]); cur = {}
    for cs in ("hf8_g3", "hf8_g0"):
        o0 = pm3(1, full_record(f"{OUT}/3a_{v}_{cs}.npz"))
        for s_mm in (0.0, 1.75, 3.5):
            c = ls_scale([o0], s_mm); f = fmet(o0, c, s_mm)
            res["rows"].append(dict(case=cs, s_mm=s_mm, kind="a", c=c, prof=o0["prof"], **f))
            if s_mm > 0:
                ob = pm3(1, full_record(f"{OUT}/3bc_s{int(round(s_mm * 100)):03d}_{cs}.npz")); cb = ls_scale([ob]); fb = fmet(ob, cb)
                res["rows"].append(dict(case=cs, s_mm=s_mm, kind="b", c=cb, prof=ob["prof"], peak_raw=float(ob["Fs0"].max()), **fb))
                cur[f"b_{cs}_{s_mm}"] = dict(dep=ob["dep"], Fs0=ob["Fs0"])
        cur[f"s0_{cs}"] = dict(dep=o0["dep"], Fs0=o0["Fs0"], Fm=o0["Fm"])
    for r in res["rows"]:
        print(r["case"], r["kind"], r["s_mm"], "c %.3f slope %.3f (sim %.2f meas %.2f) rmsL %.2f rmsU %.2f sep %.1f prof %.2f" % (
            r["c"], r["dslope"], r["slope_sim"], r["slope_meas"], r["rms_load"], r["rms_unload"], r["dsep"], r["prof"]), flush=True)
    ok = {}
    for kind in ("a", "b"):
        for s_mm in (0.0, 1.75, 3.5):
            rows = [r for r in res["rows"] if (r["kind"] == kind or s_mm == 0.0) and r["s_mm"] == s_mm]
            rows = [r for r in rows if r["kind"] == ("a" if s_mm == 0.0 else kind)]
            ok[f"{kind}_{s_mm}"] = bool(len(rows) == 2 and all(abs(r["dslope"]) <= 0.3 for r in rows))
    res["ok"] = ok; res["alignment_explains"] = any(ok.values()); print(ok)
    jdump(res, f"{OUT}/an3b.json"); jdump(cur, f"{OUT}/an3b_curves.json")

# ======================================================================================================================== 3C archive and cross-validation


def tilt_series(Rf, k0, k1):
    """Largest rotation (deg) of the body relative to frame k0 over frames k0..k1 (simulated rigid poses)."""
    return float(max(np.degrees(np.arccos(np.clip((np.trace(Rf[k0].T @ Rf[k]) - 1) / 2, -1, 1))) for k in range(k0, k1 + 1)))


def arch_take(fn):
    Z = np.load(fn); n = int(Z["take"]); cands = json.loads(str(Z["cands"])); runs = Z["runs"]; pnum = list(Z["pnum"]); f0 = int(Z["f0"]); out = []
    for j in Z["js"]:
        p = int(pnum[j]); i0, i1 = map(int, runs[j])
        for k, cd in enumerate(cands):
            if "failed" in Z.files and 0 <= int(Z["failed"][k]) <= i1 - f0:
                out.append(dict(tag=cd["tag"], ha=cd["ha"], g2=cd["g2"], hmu=cd["hmu"], take=n, poke=p, failed=True, fail_frame=int(Z["failed"][k]) + f0)); continue
            D = dict(F=Z["F"][k], f0=f0, i0=i0, i1=i1, tips=Z["tips"], axes=Z["axes"], erec=Z["erec"][k], Xkd=Z[f"Xkd_p{p}"][k], jmin_fr=Z[f"jmin_p{p}"][k],
                     invvol_fr=Z[f"inv_p{p}"][k], pose_R=Z[f"poseR_p{p}"], pose_p=Z[f"posep_p{p}"], H=Z["H"], RAD=Z["RAD"])
            o = pm3(n, D); o.update(tag=cd["tag"], ha=cd["ha"], g2=cd["g2"], hmu=cd["hmu"], poke=p, madd_max=float(Z["madd_frac"][k][i0 - f0:i1 - f0 + 1].max()),
                                    tilt_max_deg=tilt_series(Z["R"][k], max(i0 - f0, 0), i1 - f0), peak_sim=float(o["Fs0"].max()))
            out.append(o)
    return out


def load_arch(names):
    A = []
    for g in names:
        A += json.load(open(f"{OUT}/arch_{g}.json"))
    for o in A:
        for k in ("dep", "Fs0", "Fm", "prof_rings_mm"):
            if k in o:
                o[k] = np.asarray(o[k], float)
    return A


def take_metrics(recs, c):
    """Mean per-poke metrics of one take with force scale c: |dent| (valid pokes only), |slope diff|, |sep diff|, loading rms, J."""
    F = [fmet(o, c) for o in recs]; J = [jp(o, c)[0] for o in recs]; dv = [abs(o["prof"]) for o in recs if o.get("dent_valid")]
    return dict(dent=float(np.mean(dv)) if dv else None, n_dent=len(dv), slope=float(np.mean([abs(f["dslope"]) for f in F])),
                sep=float(np.mean([abs(f["dsep"]) for f in F])), rms_load=float(np.mean([f["rms_load"] for f in F])),
                rms_unload=float(np.mean([f["rms_unload"] for f in F])), J=float(np.mean(J)), n=len(recs))


def crit(m):
    ok = dict(dent=(m["dent"] is None) or m["dent"] <= 3.0, slope=m["slope"] <= 0.3, sep=m["sep"] <= 15.0, rms_load=m["rms_load"] <= 5.0)
    return ok, bool(all(ok.values()))


if MODE == "arch":
    for g in sys.argv[2:]:
        A = []
        for n in DEV:
            fn = f"{OUT}/gc_{g}_T{n}.npz"
            if os.path.exists(fn):
                A += arch_take(fn); print(g, n, len(A), flush=True)
        jdump(A, f"{OUT}/arch_{g}.json")

elif MODE == "mu2":
    A = load_arch(["mu2"]); res = {}
    for g2 in (0.3, 0.0):
        a = [o for o in A if o["g2"] == g2 and abs(o["hmu"] - MU0) < 1]; b = [o for o in A if o["g2"] == g2 and abs(o["hmu"] - 1.25 * MU0) < 1]
        a, b = a[0], b[0]; ca = ls_scale([a]); cb = ls_scale([b]); fa = fmet(a, ca); fb = fmet(b, cb)
        r = dict(peak_ratio=b["peak_sim"] / a["peak_sim"], peak_ratio_minus_1p25_rel=b["peak_sim"] / a["peak_sim"] / 1.25 - 1.0, c_ratio=ca / cb,
                 dprof=b["prof"] - a["prof"], dslope=fb["slope_sim"] - fa["slope_sim"], dsep=fb["sep_sim"] - fa["sep_sim"], drms_load=fb["rms_load"] - fa["rms_load"],
                 drms_unload=fb["rms_unload"] - fa["rms_unload"], dvr=b.get("vr", np.nan) - a.get("vr", np.nan))
        r["ok"] = bool(abs(r["peak_ratio_minus_1p25_rel"]) <= 0.01 and abs(r["dprof"]) <= 0.5 and abs(r["dslope"]) <= 0.03 and abs(r["dsep"]) <= 1.0
                       and abs(r["drms_load"]) <= 0.5 and abs(r["drms_unload"]) <= 0.5)
        res[f"g2_{g2}"] = r; print(g2, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    jdump(res, f"{OUT}/an_mu2.json")

elif MODE == "cv":
    names = sys.argv[2:]; A = load_arch(names); FAILED = sorted({(o["tag"], o["take"], o["poke"], o["fail_frame"]) for o in A if o.get("failed")})
    bad = {f[0] for f in FAILED}; A = [o for o in A if o["tag"] not in bad]                            # a candidate that blew up on any poke is out (J = inf)
    tags = sorted({o["tag"] for o in A}, key=lambda t: ([o for o in A if o["tag"] == t][0]["ha"], [o for o in A if o["tag"] == t][0]["g2"]))
    P = {t: dict(ha=[o for o in A if o["tag"] == t][0]["ha"], g2=[o for o in A if o["tag"] == t][0]["g2"], hmu=[o for o in A if o["tag"] == t][0]["hmu"]) for t in tags}
    R_ = {t: {n: [o for o in A if o["tag"] == t and o["take"] == n] for n in DEV} for t in tags}
    alphas = sorted({P[t]["ha"] for t in tags})

    def fitJ(t, takes):
        recs = [o for n in takes for o in R_[t][n]]; c = ls_scale(recs)
        return c, float(np.mean([take_metrics(R_[t][n], c)["J"] for n in takes]))

    res = dict(grids=names, failed=FAILED, cands={}, folds=[], per_take={}, valid_dent=sorted({(o["take"], o["poke"]) for o in A if o.get("dent_valid")}),
               ringfrac={f"T{o['take']}p{o['poke']}": o.get("ringfrac") for o in A if o["tag"] == tags[0]})
    for t in tags:
        c, J = fitJ(t, DEV); recs = [o for n in DEV for o in R_[t][n]]; F = [fmet(o, c) for o in recs]
        res["cands"][t] = dict(P[t], c=c, mu_eq_kPa=c * P[t]["hmu"] * (1 - G1) / 1e3, J=J, per_take_J={n: take_metrics(R_[t][n], c)["J"] for n in DEV},
                               rms_load=float(np.mean([f["rms_load"] for f in F])), rms_unload=float(np.mean([f["rms_unload"] for f in F])),
                               slope=float(np.mean([abs(f["dslope"]) for f in F])), slope_signed=float(np.mean([f["dslope"] for f in F])),
                               sep=float(np.mean([abs(f["dsep"]) for f in F])), sep_signed=float(np.mean([f["dsep"] for f in F])),
                               dent_valid=[o["prof"] for o in recs if o.get("dent_valid")], dent_all_median=float(np.median([o["prof"] for o in recs])),
                               jmin=float(min(o["jmin"] for o in recs)), inv_ml_max=float(max(o["inv_ml"] for o in recs)), tilt_max=float(max(o["tilt_max_deg"] for o in recs)),
                               ke_ie_max=float(np.nanmax([o.get("ke_ie_max", np.nan) for o in recs])), madd_max=float(max(o["madd_max"] for o in recs)))
    best_all = min(tags, key=lambda t: res["cands"][t]["J"]); res["best_all"] = best_all
    for h in DEV:
        tr = [n for n in DEV if n != h]; fits = {t: fitJ(t, tr) for t in tags}; b = min(tags, key=lambda t: fits[t][1]); c = fits[b][0]
        m = take_metrics(R_[b][h], c); ok, allok = crit(m)
        res["folds"].append(dict(held_out=h, best=b, ha=P[b]["ha"], g2=P[b]["g2"], c=c, mu_eq_kPa=c * P[b]["hmu"] * (1 - G1) / 1e3, J_train=fits[b][1], held=m, ok=ok, pass_=allok,
                                 J_train_all={t: fits[t][1] for t in tags}))
    for n in DEV:
        fits = {t: fitJ(t, [n]) for t in tags}; b = min(tags, key=lambda t: fits[t][1])
        res["per_take"][n] = dict(best=b, ha=P[b]["ha"], g2=P[b]["g2"], c=fits[b][0], mu_eq_kPa=fits[b][0] * P[b]["hmu"] * (1 - G1) / 1e3, J=fits[b][1])
    fa = [f["ha"] for f in res["folds"]]; fg = [f["g2"] for f in res["folds"]]
    ia = [alphas.index(a) for a in fa]
    res["stable"] = dict(alpha_adjacent=bool(max(ia) - min(ia) <= 1), g2_range=float(max(fg) - min(fg)), stable=bool(max(ia) - min(ia) <= 1 and max(fg) - min(fg) <= 0.1 + 1e-9))
    res["n_pass"] = int(sum(f["pass_"] for f in res["folds"])); res["adopt"] = bool(res["n_pass"] >= 5)
    nm = "_".join(names); jdump(res, f"{OUT}/an_cv_{nm}.json")
    for t in tags:
        r = res["cands"][t]
        print(f"{t}: J {r['J']:.2f} c {r['c']:.3f} mu_eq {r['mu_eq_kPa']:.1f} rmsL {r['rms_load']:.2f} rmsU {r['rms_unload']:.2f} slope {r['slope']:.3f} ({r['slope_signed']:+.3f}) "
              f"sep {r['sep']:.1f} ({r['sep_signed']:+.1f}) dent {np.round(r['dent_valid'], 2).tolist()} jmin {r['jmin']:.3f} inv {r['inv_ml_max']:.2f} tilt {r['tilt_max']:.0f}", flush=True)
    for f in res["folds"]:
        m = f["held"]; print(f"fold T{f['held_out']}: {f['best']} c {f['c']:.3f} | dent {m['dent']} slope {m['slope']:.3f} sep {m['sep']:.1f} rmsL {m['rms_load']:.2f} | pass {f['pass_']}", flush=True)
    print("per take:", {n: v["best"] for n, v in res["per_take"].items()}, "best all:", best_all, "stable:", res["stable"], "pass", res["n_pass"], "adopt", res["adopt"])

# ======================================================================================================================== 3D drops (stage 2 drop accounting, geometry as a parameter)
if MODE in ("drops", "dcv"):
    import drop_data as DD
    from drop_eval import DropProblem
    from scipy.spatial.transform import Rotation as Rot
    S1 = os.path.expanduser("~/r2s_pokeflex/stage1"); A5 = json.load(open(f"{S1}/out/data1a.json"))["1A5"]
    H9, RAD9 = M9["H"].astype(float), float(M9["RAD"])
    dp = DropProblem(f"{PH}/takes/FoamDice_drops.npz", f"{PH}/takes/dice_mesh_u9.npz", f"{PH}/takes/drop_poses.npz", f"{PH}/takes/drop_flight.npz")
    FL = np.load(f"{PH}/takes/drop_flight.npz"); G, K = dp.g_eff, dp.k; FPSD = 60.0; MASS = 0.140
    VAR = [(thr, nf) for thr in (0.02, 0.03, 0.04) for nf in (8, 5)]

    def support(R, t, H, RAD):
        d = R.T @ np.array([0, 0, -1.0]); q = np.sign(d) * (H - RAD) + RAD * d / np.linalg.norm(d); return R @ q + t

    def windows(R, t, low, thr, nfit, start=0):
        n = len(t); j = start
        while j < n and low[j] > thr:
            j += 1
        a1 = j - 1; k = j
        while k < n and low[k] <= thr:
            k += 1
        b0 = k; e = b0
        while e + 1 < n and low[e + 1] > thr:
            e += 1
        a0 = max(start, a1 - nfit + 1) if nfit else start; b1 = min(e, b0 + nfit - 1) if nfit else min(e, b0 + 29)
        return a0, a1, b0, b1, j

    def account(R, t, low, thr, nfit, Ib, H, RAD, start=0):
        a0, a1, b0, b1, jc = windows(R, t, low, thr, nfit, start)
        if a1 - a0 < 2 or b1 - b0 < 3:
            return None
        fpre = DD.fit_flights([t[a0:a1 + 1]], g_eff=G, k=K); s_ = fpre["states"][0]; _, vel = DD.flight(s_[:3], s_[3:], G, K, a1 - a0 + 1); v_a = vel[-1]
        fpost = DD.fit_flights([t[b0:b1 + 1]], g_eff=G, k=K); v_b = fpost["states"][0][3:]
        Ra, w_a = DropProblem._spin_fit(R[a0:a1 + 1]); Rb, w_b = DropProblem._spin_fit(R[b0:b1 + 1])
        Rb0 = Rot.from_rotvec(-w_b * (b1 - b0) / FPSD).as_matrix() @ Rb
        dtw = (b0 - a1) / FPSD; drag = MASS * K * 0.5 * (np.linalg.norm(v_a) * v_a + np.linalg.norm(v_b) * v_b) * dtw
        Jc = MASS * (v_b - v_a) + MASS * np.array([0, 0, G]) * dtw + drag
        dL = Rb0 @ Ib @ Rb0.T @ w_b - Ra @ Ib @ Ra.T @ w_a
        rg = support(Ra, t[a1], H, RAD) - t[a1]; h = float(-rg[2])
        y = (dL[0] - h * Jc[1]) / Jc[2]; x = -(dL[1] + h * Jc[0]) / Jc[2]; resid = dL[2] - (x * Jc[1] - y * Jc[0])
        return dict(v_b=v_b, w_b=w_b, J=Jc, dL=dL, h=h, rc=np.array([x, y]), resid_z=float(resid), tn=float(np.hypot(Jc[0], Jc[1]) / Jc[2]))

    def med(acc, k):
        return np.median([a[k] for a in acc if a is not None], 0)

    def post_state(i, Rs, cs, Ib, H, RAD):
        st = dp.start[i]; j0 = st["j0"]; Pz = dp.poses[i]; R_d, t_d = Pz["R"], Pz["t"]; st0 = [int(m_[1]) for m_ in FL["meta"] if int(m_[0]) == i][0]
        Rcat = np.concatenate([R_d[:j0], Rs]); tcat = np.concatenate([t_d[:j0], cs])
        low = np.concatenate([DD.low_point(R_d[:j0], t_d[:j0], H9, RAD9), DD.low_point(Rs, cs, H, RAD)]) - st["zf"]
        good = [a for a in (account(Rcat, tcat, low, thr, nf, Ib, H, RAD, start=st0) for thr, nf in VAR) if a is not None]
        rc_data = np.array(A5[str(i)]["data"]["rc_mm"]); w_data = A5[str(i)]["data"]["wb_abs"][0]
        w_b = med(good, "w_b"); v_b = med(good, "v_b"); J = med(good, "J"); dL = med(good, "dL"); rc = 1e3 * med(good, "rc")
        wabs = float(np.median([np.linalg.norm(a["w_b"]) for a in good])); vh = float(np.median([np.hypot(*a["v_b"][:2]) for a in good]))
        return dict(w_b=w_b.tolist(), wb_abs=wabs, v_b=v_b.tolist(), vh_b=vh, vh_vec=v_b[:2].tolist(), vz_b=float(v_b[2]), J=J.tolist(), dL_mNms=(1e3 * dL).tolist(),
                    rc_mm=rc.tolist(), gap_to_data_mm=float(np.hypot(*(rc - rc_data))), tn_ratio=float(np.median([a["tn"] for a in good])), wb_ratio_to_data=wabs / w_data,
                    n_windows=len(good))

    def data_block(i):
        d = A5[str(i)]["data"]
        return dict(rc_mm=d["rc_mm"], wb_abs=d["wb_abs"][0], wb_range=d["wb_abs"][1:], vh_b=d["vh_b"][0], v_b=d["v_b"], vz_b=d["v_b"][2], w_b=d["w_b"], J=d["J"],
                    tn_ratio=d["tn_ratio"][0], dL_mNms=d["dL_mNms"])

    def hooks(Z):
        rec = Z["rec"]; Mt = float(Z["M"]); c_st = rec[:, 9:12] / Mt; on = np.where(rec[:, 0] > 0)[0]; dts = Z["dts"]; tt = np.cumsum(dts) - dts[0]
        gaps = np.where(np.diff(tt[on]) > 0.005)[0]; ep = on[: (gaps[0] + 1 if len(gaps) else len(on))]; e0, e1 = int(ep[0]), int(ep[-1])
        sl = slice(e0, e1 + 1); Jn = rec[sl, 0]; Jt = rec[sl, 1:3]; Sx = rec[sl, 3:6]; Lt = rec[sl, 6:9]; cc = c_st[sl]
        Ln = np.cross(Sx - cc * Jn[:, None], np.array([0, 0, 1.0])).sum(0); Ltc = (Lt - np.cross(cc, np.c_[Jt, np.zeros(len(Jt))])).sum(0)
        ncen = (Sx.sum(0) / Jn.sum()) - cc[len(cc) // 2]
        return dict(duration_ms=1e3 * float(tt[e1] - tt[e0] + dts[e1]), Jn=float(Jn.sum()), Jt_abs=float(np.hypot(*Jt.sum(0))), tn_ratio=float(np.hypot(*Jt.sum(0)) / Jn.sum()),
                    L_normal_mNms=(1e3 * Ln).tolist(), L_tangential_mNms=(1e3 * Ltc).tolist(), L_normal_abs=1e3 * float(np.linalg.norm(Ln[:2])),
                    L_tangential_abs=1e3 * float(np.linalg.norm(Ltc[:2])), L_total_abs=1e3 * float(np.linalg.norm((Ln + Ltc)[:2])),
                    normal_centroid_horiz_mm=1e3 * float(np.hypot(*ncen[:2])), pen_max_mm=1e3 * float(rec[sl, 16].max()))

    def drop_case(fn):
        Z = np.load(fn); c = json.loads(str(Z["case"])); i = c["drop"] - 1
        out = dict(case=c, **post_state(i, Z["R"], Z["c"], Z["Ib"], np.asarray(Z["H"], float), float(Z["RAD"])), hooks=hooks(Z), jmin=float(Z["jrun"].min()))
        d = data_block(i); out["err"] = dict(vz=out["vz_b"] - d["vz_b"], vh=out["vh_b"] - d["vh_b"], w_rel=out["wb_abs"] / d["wb_abs"] - 1.0)
        return out

if MODE == "drops":
    tag = sys.argv[2]; res = dict(tag=tag, data={f"D{i + 1}": data_block(i) for i in range(3)}, cases=[])
    for fn in sorted(f for f in os.listdir(OUT) if f.startswith(f"dr_{tag}_") and f.endswith(".npz")):
        o = drop_case(f"{OUT}/{fn}"); o["file"] = fn; res["cases"].append(o); c = o["case"]; h = o["hooks"]
        print(fn[3:-4], "|w| %.2f (%.2f) vz %.3f (%.3f) vh %.3f (%.3f) gap %.1f mm tn %.3f Ln %.1f Lt %.1f Ltot %.1f cen %.1f" % (
            o["wb_abs"], res["data"][f"D{c['drop']}"]["wb_abs"], o["vz_b"], res["data"][f"D{c['drop']}"]["vz_b"], o["vh_b"], res["data"][f"D{c['drop']}"]["vh_b"],
            o["gap_to_data_mm"], h["tn_ratio"], h["L_normal_abs"], h["L_tangential_abs"], h["L_total_abs"], h["normal_centroid_horiz_mm"]), flush=True)
    jdump(res, f"{OUT}/an_drop_{tag}.json")

elif MODE == "dcv":
    tag = sys.argv[2]; A = json.load(open(f"{OUT}/an_drop_{tag}.json")); data = A["data"]

    def Jd(o):
        e = o["err"]; d = o["case"]["drop"]; J = (e["vz"] / 0.10) ** 2 + (e["w_rel"] / 0.30) ** 2
        return J + ((e["vh"] / 0.20) ** 2 if d != 2 else 0.0)                                            # D2: |v_h| reported apart (x anomaly)
    keys = sorted({(o["case"]["g1"], o["case"]["mu_f"]) for o in A["cases"]})
    tab = {k: {o["case"]["drop"]: o for o in A["cases"] if (o["case"]["g1"], o["case"]["mu_f"]) == k} for k in keys}
    res = dict(tag=tag, table=[], loo=[])
    for k in keys:
        row = dict(g1=k[0], mu=k[1], J={d: Jd(o) for d, o in tab[k].items()}, err={d: o["err"] for d, o in tab[k].items()}, wb={d: o["wb_abs"] for d, o in tab[k].items()},
                   vz={d: o["vz_b"] for d, o in tab[k].items()}, vh={d: o["vh_b"] for d, o in tab[k].items()}, gap={d: o["gap_to_data_mm"] for d, o in tab[k].items()})
        row["J_mean"] = float(np.mean(list(row["J"].values()))); res["table"].append(row)
        print(k, "J", round(row["J_mean"], 2), {d: (round(e["vz"], 3), round(e["vh"], 3), round(e["w_rel"], 3)) for d, e in row["err"].items()}, flush=True)
    for h in (1, 2, 3):
        tr = [d for d in (1, 2, 3) if d != h]; b = min(res["table"], key=lambda r: np.mean([r["J"][d] for d in tr if d in r["J"]]))
        e = b["err"][h]; ok = dict(vz=abs(e["vz"]) <= 0.10, vh=abs(e["vh"]) <= 0.20 if h != 2 else None, w=abs(e["w_rel"]) <= 0.30)
        res["loo"].append(dict(held_out=h, g1=b["g1"], mu=b["mu"], err=e, ok=ok)); print("LOO D%d ->" % h, b["g1"], b["mu"], e, ok, flush=True)
    best = min(res["table"], key=lambda r: r["J_mean"]); res["best"] = dict(g1=best["g1"], mu=best["mu"], err=best["err"])
    res["best"]["ok_D1_D3"] = bool(all(abs(best["err"][d]["vz"]) <= 0.10 and abs(best["err"][d]["vh"]) <= 0.20 and abs(best["err"][d]["w_rel"]) <= 0.30 for d in (1, 3)))
    print("best", res["best"]); jdump(res, f"{OUT}/an_dcv_{tag}.json")
