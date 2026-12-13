
# ======================================================================================================== 4B: archives, two-pass scaling, cross-validation
if MODE in ("reg41", "arch4", "c", "cv4", "screen", "curves4"):
    _argv = sys.argv; sys.argv = ["s3_an.py", "none"]; sys.path[:0] = [S3, HOME + "/stage2"]
    import s3_an as A3
    sys.argv = _argv
    A2 = A3.A2
    G4 = json.load(open(f"{OUT}/geo4a3.json")); HF = 0.5e-3 * np.asarray(G4["L_mm"], float); RF = 1e-3 * float(G4["r_mm"]); POSES = G4["poses"]
    MESHES = {}

    def mesh_obs(key):
        if key not in MESHES:
            M = np.load(f"{PH}/takes/dice_mesh_u9.npz") if key == "u9" else np.load(f"{OUT}/mesh_{key}.npz")
            MESHES[key] = (M["V"], M["T"], A2.observe_mesh(M["V"], M["tri"]))
        return MESHES[key]

    def top_sdf(n, i0, xy):
        """New top estimate (4A.3): fused-shape surface height above xy in the pose fitted at the first frame of the poke."""
        P_ = POSES[f"T{n}f{i0}"]; R_ = np.asarray(P_["R"]); t_ = np.asarray(P_["t"]); hp = HF[np.argsort(P_["perm"])]
        return surf_height(R_, t_, hp, RF, xy)

    def pm4(n, D, key):
        tk, pts = A2.take(n); Fraw = tk["F"][:, 2]; nfa = len(Fraw); V, T, OBS = mesh_obs(key)
        f0, i0, i1 = int(D["f0"]), int(D["i0"]), int(D["i1"]); tips = D["tips"]; axes = D["axes"]; fr = np.arange(i0, i1 + 1); z = tips[fr - f0, 2]
        kd = int(np.argmin(z)); kdi = i0 + kd; xy = tips[kdi - f0, :2]
        s_rest = top_sdf(n, i0, xy); dep = 1e3 * (s_rest - z); pre = tk["F"][max(i0 - 3, 0):i0 + 2, 2].mean()
        Fs0 = D["F"][fr - f0, 2]; Fm = np.interp(fr - A2.DHAT * A2.FPS, np.arange(nfa), Fraw) - pre
        X = np.asarray(D["Xkd"], float); pd = A2.ringstats(pts[kdi], xy); ps = A2.ringstats(OBS(X, kdi), xy); dprof = ps[:, :2] - pd[:, :2]
        o = dict(take=n, i0=i0, i1=i1, kd=kd, dep=dep, Fs0=Fs0, Fm=Fm, prof=float(1e3 * np.nanmedian(dprof[A2.m5080, 0])), prof_rings_mm=1e3 * dprof[:, 0],
                 jmin=float(np.min(D["jmin_fr"])), inv_ml=float(1e6 * np.max(D["invvol_fr"])), s_rest_mm=1e3 * s_rest,
                 D_meas=loop_metrics(dep, Fm, kd)["D"], D_sim=loop_metrics(dep, Fs0, kd)["D"])
        if "erec" in D:
            E = D["erec"]; k = fr - f0; kp = k[int(np.argmax(Fs0))]; L = [j for j in k if j <= kp and D["F"][j, 2] > 2.0]
            o["ke_ie_max"] = float((E[L, 1] / np.maximum(E[L, 0], 1e-30)).max()) if L else np.nan
        o["ringfrac"] = A3.ring_fraction(xy, np.asarray(D["pose_R"]), np.asarray(D["pose_p"]), np.asarray(D["H"], float), float(D["RAD"]))
        o["dent_valid"] = bool(o["ringfrac"] >= A3.RING_MIN)
        return o

    def arch4(fn):
        Z = np.load(fn); n = int(Z["take"]); key = str(Z["mesh"]); cands = json.loads(str(Z["cands"])); runs = Z["runs"]; pnum = list(Z["pnum"]); f0 = int(Z["f0"]); out = []
        for j in Z["js"]:
            p = int(pnum[j]); i0, i1 = map(int, runs[j])
            for k, cd in enumerate(cands):
                base = dict(tag=cd["tag"], take=n, poke=p, cand=cd)
                if 0 <= int(Z["failed"][k]) <= i1 - f0:
                    out.append(dict(base, failed=True, fail_frame=int(Z["failed"][k]) + f0)); continue
                D = dict(F=Z["F"][k], f0=f0, i0=i0, i1=i1, tips=Z["tips"], axes=Z["axes"], erec=Z["erec"][k], Xkd=Z[f"Xkd_p{p}"][k], jmin_fr=Z[f"jmin_p{p}"][k],
                         invvol_fr=Z[f"inv_p{p}"][k], pose_R=Z[f"poseR_p{p}"], pose_p=Z[f"posep_p{p}"], H=Z["H"], RAD=Z["RAD"])
                o = pm4(n, D, key); o.update(base, madd_max=float(Z["madd_frac"][k][i0 - f0:i1 - f0 + 1].max()), tilt_max_deg=A3.tilt_series(Z["R"][k], max(i0 - f0, 0), i1 - f0),
                                            peak_sim=float(o["Fs0"].max())); out.append(o)
        return out

    def load4(names):
        A = []
        for g in names:
            A += json.load(open(f"{OUT}/arch4_{g}.json"))
        for o in A:
            for k in ("dep", "Fs0", "Fm", "prof_rings_mm"):
                if k in o:
                    o[k] = np.asarray(o[k], float)
        return A

    def tm5(recs, c):
        F = [A3.fmet(o, c) for o in recs]; J = [A3.jp(o, c)[0] for o in recs]; dv = [abs(o["prof"]) for o in recs if o.get("dent_valid")]
        return dict(dent=float(np.mean(dv)) if dv else None, n_dent=len(dv), slope=float(np.mean([abs(f["dslope"]) for f in F])), sep=float(np.mean([abs(f["dsep"]) for f in F])),
                    rms_load=float(np.mean([f["rms_load"] for f in F])), rms_unload=float(np.mean([f["rms_unload"] for f in F])), J=float(np.mean(J)), n=len(recs),
                    dD=float(np.mean([o["D_sim"] - o["D_meas"] for o in recs])))

    def crit5(m):
        ok = dict(dent=(m["dent"] is None) or m["dent"] <= 3.0, slope=m["slope"] <= 0.3, sep=m["sep"] <= 15.0, rms_load=m["rms_load"] <= 5.0, rms_unload=m["rms_unload"] <= 5.0)
        return ok, bool(all(ok.values()))

if MODE == "reg41":
    a = A3.short(A2.poke_metrics(f"{OUT}/reg41_v3.npz", scale=True)); b = A3.short(A2.poke_metrics(f"{OUT}/reg41_v4.npz", scale=True)); d = A3.compare(b, a)
    jdump(dict(v3=a, v4=b, diff=d), f"{OUT}/reg41.json"); print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items()})

elif MODE == "arch4":
    for g in sys.argv[2:]:
        A = []
        for n in DEV:
            fn = f"{OUT}/tk_{g}_T{n}.npz"
            if os.path.exists(fn):
                A += arch4(fn); print(g, n, len(A), flush=True)
        jdump(A, f"{OUT}/arch4_{g}.json")

elif MODE == "c":                                                                                      # pass 1 -> pass 2 spec: stress scale x c (all pokes of the run)
    g = sys.argv[2]; A = [o for o in load4([g]) if not o.get("failed")]; spec = json.load(open(f"{OUT}/spec_{g}.json")); out = []
    for cd in spec["cands"]:
        recs = [o for o in A if o["tag"] == cd["tag"]]; c = A3.ls_scale(recs) if recs else float("nan"); nc = dict(cd); nc["hmu"] = cd["hmu"] * c; nc["c_pass1"] = c; out.append(nc)
        print(cd["tag"], "c %.4f" % c, "hmu %.1f -> %.1f" % (cd["hmu"], nc["hmu"]), flush=True)
    jdump(dict(spec, cands=out, pass1=g), f"{OUT}/spec_{g}2.json")

elif MODE in ("cv4", "screen"):
    names = sys.argv[2:]; A = load4(names); failed = sorted({(o["tag"], o["take"], o["poke"]) for o in A if o.get("failed")}); bad = {f[0] for f in failed}
    A = [o for o in A if o["tag"] not in bad]; tags = list(dict.fromkeys(o["tag"] for o in A)); takes = sorted({o["take"] for o in A})
    R_ = {t: {n: [o for o in A if o["tag"] == t and o["take"] == n] for n in takes} for t in tags}; cand = {o["tag"]: o["cand"] for o in A}
    res = dict(runs=names, failed=failed, takes=takes, cands={}, valid_dent=sorted({f"T{o['take']}p{o['poke']}" for o in A if o.get("dent_valid")}))

    def fitJ(t, tk_):
        recs = [o for n in tk_ for o in R_[t][n]]; c = A3.ls_scale(recs); return c, float(np.mean([tm5(R_[t][n], c)["J"] for n in tk_]))
    for t in tags:
        c, J = fitJ(t, takes); m = tm5([o for n in takes for o in R_[t][n]], c); cd = cand[t]; g1 = cd.get("g1", 0.4)
        e0 = cd["hmu"] * c * ((1.0 / cd["ha"] + cd.get("eta", 0.0)) if cd.get("law", 0) == 1 else 2.0)
        res["cands"][t] = dict(cand=cd, c=c, J=J, scale_eq_kPa=c * cd["hmu"] * (1 - g1) / 1e3, E0_eq_kPa=e0 * (1 - g1) / 1e3, per_take_J={n: tm5(R_[t][n], c)["J"] for n in takes},
                               dent_valid=[o["prof"] for n in takes for o in R_[t][n] if o.get("dent_valid")], slope_signed=float(np.mean([A3.fmet(o, c)["dslope"] for n in takes for o in R_[t][n]])),
                               sep_signed=float(np.mean([A3.fmet(o, c)["dsep"] for n in takes for o in R_[t][n]])), jmin=float(min(o["jmin"] for n in takes for o in R_[t][n])),
                               inv_ml_max=float(max(o["inv_ml"] for n in takes for o in R_[t][n])), madd_max=float(max(o["madd_max"] for n in takes for o in R_[t][n])), **m)
        r_ = res["cands"][t]
        print(f"{t}: J {J:.2f} c {c:.3f} eq {r_['scale_eq_kPa']:.2f} kPa E0eq {r_['E0_eq_kPa']:.1f} | rmsL {m['rms_load']:.2f} rmsU {m['rms_unload']:.2f} slope {m['slope']:.3f} ({r_['slope_signed']:+.3f}) "
              f"sep {m['sep']:.1f} ({r_['sep_signed']:+.1f}) dent {np.round(r_['dent_valid'], 1).tolist()} dD {m['dD']:+.3f} | jmin {r_['jmin']:.2f} inv {r_['inv_ml_max']:.1f}", flush=True)
    res["best_all"] = min(tags, key=lambda t: res["cands"][t]["J"])
    if MODE == "cv4":
        res["folds"] = []
        for h in takes:
            tr = [n for n in takes if n != h]; fits = {t: fitJ(t, tr) for t in tags}; b = min(tags, key=lambda t: fits[t][1]); c = fits[b][0]
            m = tm5(R_[b][h], c); ok, allok = crit5(m)
            res["folds"].append(dict(held_out=h, best=b, c=c, J_train=fits[b][1], held=m, ok=ok, pass_=allok))
            print(f"fold T{h}: {b} c {c:.3f} | dent {m['dent']} slope {m['slope']:.3f} sep {m['sep']:.1f} rmsL {m['rms_load']:.2f} rmsU {m['rms_unload']:.2f} | pass {allok}", flush=True)
        res["n_pass"] = sum(f["pass_"] for f in res["folds"]); res["adopt"] = res["n_pass"] >= 5
        res["per_criterion"] = {k: sum(f["ok"][k] for f in res["folds"]) for k in ("dent", "slope", "sep", "rms_load", "rms_unload")}
        res["per_take_best"] = {n: min(tags, key=lambda t: fitJ(t, [n])[1]) for n in takes}
        print("pass", res["n_pass"], "/", len(takes), res["per_criterion"], "| per take", res["per_take_best"], "| best all", res["best_all"])
    jdump(res, f"{OUT}/an4_{MODE}_{'_'.join(names)}.json")

elif MODE == "curves4":                                                                                # curves of one candidate for figures
    names = sys.argv[3:]; tag = sys.argv[2]; A = [o for o in load4(names) if o["tag"] == tag and not o.get("failed")]; c = A3.ls_scale(A)
    jdump(dict(tag=tag, c=c, pokes=[dict(take=o["take"], poke=o["poke"], dep=o["dep"], Fm=o["Fm"], Fs=c * o["Fs0"], kd=o["kd"], prof_rings_mm=o["prof_rings_mm"],
                                        dent_valid=o["dent_valid"], prof=o["prof"]) for o in A]), f"{OUT}/curves4_{tag}.json"); print(len(A), "pokes, c", c)
