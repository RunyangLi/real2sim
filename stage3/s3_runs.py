"""Stage 3 simulation runs (variant module s3_var; production code and stages 0-2 untouched). Products: ~/r2s_pokeflex/stage3/out
    python s3_runs.py bench                      cost per substep of the kernels (stage 2 / stage 3, float64 / float32, instances)
    python s3_runs.py 3a VARIANT [CASE ...]      3A: T1 run to poke 3 + 6 frames (stage 2 reference protocol), one acceleration variant
    python s3_runs.py seg VARIANT                3A: poke segments of T1 started from the anchored states of the continuous run, vs continuous
    python s3_runs.py 3b                         3B(b): stick lowered by s
    python s3_runs.py anc TAKE                   continuous take run (reference material) that stores the anchored start states of every poke
    python s3_runs.py grid NAME TAKE             3C: one batch of materials on every development poke of a take (segments)
    python s3_runs.py drop ...                   3D runs
T6 and T7 are never loaded here (the take list is fixed to the development set).
"""
import os, sys, json, time, numpy as np
S3 = os.path.expanduser("~/r2s_pokeflex/stage3"); OUT = S3 + "/out"; os.makedirs(OUT, exist_ok=True)
S2 = os.path.expanduser("~/r2s_pokeflex/stage2")
MODE = sys.argv[1] if len(sys.argv) > 1 else "none"
_argv = sys.argv; sys.argv = ["s2_runs.py", "none"]; sys.path[:0] = [S3, S2]
import s2_runs as R                                                                                    # stage 2 helpers (setup_take, load_mesh, sim9 ...)
sys.argv = _argv
import warp as wp
import unified_sim as US
import s2_var as S2V
import s3_var as S3V

DEV_TAKES = (1, 2, 3, 4, 5, 8)                                                                         # development takes; T6, T7 excluded
MU0 = R.MU0; E0, NU = R.E0, R.NU
CH = json.load(open(f"{S2}/out/choice2a.json")); KA = CH["kA"]; ZETA = CH["zeta"]
NHDT = min(0.4 * R.sim9.dt_stable(E0, NU), 0.9 / 2e4, S2V.contact_dt(R.sim9, KA)[0])                 # the stage 2 neo-Hookean step on the 9 mm mesh
DT_T = 0.5 * NHDT                                                                                      # mass-scaling target step
TAUS = (0.003, 0.3)
VARIANTS = {                                                                                           # 3A acceleration variants
    "a0": dict(mat=2),                                                                                 # float32 constitutive evaluation only
    "a1": dict(mat=2, hlmin=0.10), "a2": dict(mat=2, hlmin=0.15),                                      # stretch floor
    "a3": dict(mat=2, dt_target=DT_T),                                                                 # selective mass scaling
    "a4": dict(mat=2, ts=2.0), "a5": dict(mat=2, ts=4.0),                                              # time scaling
    "a6": dict(mat=2, dt_target=DT_T, ts=2.0), "a7": dict(mat=2, dt_target=DT_T, ts=4.0),             # combinations
    "a8": dict(mat=2, hlmin=0.15, ts=4.0),
}
REF = {"hf8_g3": dict(ha=8.0, g=[0.3, 0.3]), "hf8_g0": dict(ha=8.0, g=[0.3, 0.0])}


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


def jload(path, default):
    return json.load(open(path)) if os.path.exists(path) else default


def log(name, entry):
    L = jload(f"{OUT}/{name}.json", []); L.append(entry); jdump(L, f"{OUT}/{name}.json"); print(entry, flush=True)


SIMS = {}


def batch_sim(n):
    """Simulation object of n copies of the 9 mm mesh (n = 1: the stage 2 sim9)."""
    if n not in SIMS:
        if n == 1:
            SIMS[1] = (R.sim9, np.zeros(len(R.T9), np.int32), np.zeros(len(R.V9), np.int32), np.zeros((1, 3)))
        else:
            Vb, Tb, trib, ni, ti, off = S3V.make_batch(R.V9, R.T9, R.tri9, n)
            SIMS[n] = (US.UniSim(Vb, Tb, 0.140 * n, device=R.DEV, tri=trib), ti, ni, off)
    return SIMS[n]


def run_batch(X1, tips, axes, mats, method, anchors=None, win=None, n_run=None, keep_anchor=False, settle=0.2, dz=0.0, taus=TAUS):
    """Run len(mats) instances (one material each: dict(hmu, ha, g)) with the method switches; X1: start positions of one instance;
    dz: the stick trajectory moved down by dz (3B(b))."""
    n = len(mats); sim, ti, ni, off = batch_sim(n)
    X0 = np.concatenate([X1 + off[k] for k in range(n)])
    tp = np.asarray(tips, float).copy(); tp[:, 2] -= dz
    kw = dict(method); mat = kw.pop("mat", 2)
    r = S3V.run_poke_v3(sim, X0, tp, axes, V1=R.V9, n_inst=n, tinst=ti, ninst=ni, off=off, mat=mat, hmu=[m["hmu"] for m in mats],
                        ha=[m["ha"] for m in mats], gterms=[m["g"] for m in mats], taus=taus, kA=KA, zeta=ZETA, settle=settle, anchors=anchors,
                        keep_anchor=keep_anchor, win=win, n_run=n_run, **kw)
    return r


def save_inst(r, k, fn, meta):
    """Instance k of a run in the stage 2 npz layout (+ stage 3 records)."""
    ix = r["nidx"][k]; ne1 = len(R.T9); te = slice(k * ne1, (k + 1) * ne1); off = r["off"][k]
    np.savez_compressed(fn, F=r["F"][k], Ffloor=r["recf"][k][:, 6], rec=r["rec"][k], recf=r["recf"][k], R=r["R"][k], c=r["c"][k],
                        Xw=(r["Xw"][:, ix] - off).astype(np.float32), JF=r["JF"][:, te], jrun=r["jrun"][te], jstep=r["jstep"][te], win=np.array(r["win"]),
                        sub=r["sub"], dt=r["dt"], dt_frames=r["dt_frames"], kt_frames=r["kt_frames"], sub_w=r["sub_w"], sub_f=r["sub_f"],
                        sub_needed_max=r["sub_needed_max"], sub_cap=r["sub_cap"], T=R.T9, tri=R.tri9, V=R.V9, nrun=r["nf"], erec=r["erec"][k],
                        madd_frac=r["madd_frac"][k], ts=r["ts"], wall=r["wall"], nsub=r["nsub"], n_inst=len(r["nidx"]),
                        anchors=json.dumps({str(a): b[k] for a, b in r["anchors"].items()}),
                        meta=json.dumps({kk: v for kk, v in meta.items() if not isinstance(v, np.ndarray)}, default=float), **{kk: v for kk, v in meta.items() if kk in
                        ("f0", "i0", "i1", "lift", "tips", "axes")})


SETUP = {}


def setup(n):
    assert n in DEV_TAKES
    if n not in SETUP:
        SETUP[n] = R.setup_take(n, R.V9)
    return SETUP[n]


def run_segment(n, j, mats, meth, X1, dz=0.0, post=6, taus=TAUS):
    """Poke j (index into setup(n)["runs"]) as an independent segment: start at the anchor frame of the poke (frame i0 - f0 of the
    continuous run) from the anchored positions X1 (zero velocity, relaxed Prony history), settle, run to i1 + post.
    Records padded with frame 0 so that the stage 2 metric code reads the segment like a continuous run (f0 = data frame of frame 0)."""
    s = setup(n); i0, i1 = s["runs"][j]; f0 = s["f0"]; ka = i0 - f0; ke = min(len(s["tips"]) - 1, i1 - f0 + post)
    tips = s["tips"][ka:ke + 1]; axes = s["axes"][ka:ke + 1]; w1 = i1 - i0
    r = run_batch(X1, tips, axes, mats, meth, win=(1, w1), dz=dz, taus=taus)
    ni = len(mats); off = batch_sim(ni)[3]; X0b = np.concatenate([X1 + off[k] for k in range(ni)])
    r["rec"] = np.concatenate([np.zeros((ni, 1, r["rec"].shape[2])), r["rec"]], 1); r["Xw"] = np.concatenate([X0b[None].astype(np.float32), r["Xw"]], 0)
    r["JF"] = np.concatenate([np.full((1, r["JF"].shape[1]), 1e9, np.float32), r["JF"]], 0); r["sub_w"] = np.concatenate([[r["sub"]], r["sub_w"]]); r["win"] = (0, w1)
    meta = dict(f0=f0 + ka, i0=i0, i1=i1, lift=s["lift"], tips=tips, axes=axes, take=n, poke=s["pnum"][j], ka=ka, dz=dz, method=meth,
                pose_R=np.asarray(s["poses"][j][0]), pose_p=np.asarray(s["poses"][j][1]))
    return r, meta


def start_state(n, j, anc_file):
    """Start positions of poke j: the setup start for the first poke, else the anchored positions kept by a continuous run."""
    s = setup(n)
    if j == 0:
        return s["X0"]
    ka = s["runs"][j][0] - s["f0"]; return np.load(anc_file)[f"k{ka}"]


EXCL = {(3, 5)}                                                                                        # rounded-stick poke: not used for the material


def save_compact(r, meta, fn, cands):
    """All instances of a segment run, compact: forces, poses, energies, added mass, records, the positions at the deepest frame,
    per-frame minimum J (over the substeps) and inverted volume of the window frames."""
    ni = len(r["nidx"]); w0, w1 = r["win"]; i0, i1 = meta["i0"], meta["i1"]; f0s = meta["f0"]; fr = np.arange(i0, i1 + 1)
    kdi = i0 + int(np.argmin(meta["tips"][fr - f0s, 2])); row = kdi - f0s - w0; ne1 = len(R.T9); vol0 = R.sim9.vol
    Xkd = np.stack([r["Xw"][row][r["nidx"][k]] - r["off"][k] for k in range(ni)]).astype(np.float32)
    JF = [r["JF"][:, k * ne1:(k + 1) * ne1] for k in range(ni)]
    np.savez_compressed(fn, F=r["F"], R=r["R"], c=r["c"], erec=r["erec"], madd_frac=r["madd_frac"], rec=r["rec"], recf=r["recf"], Xkd=Xkd, kdi=kdi,
                        jmin_fr=np.stack([J.min(1) for J in JF]), invvol_fr=np.stack([(vol0[None] * (J < 0)).sum(1) for J in JF]),
                        jrun_min=np.array([r["jrun"][k * ne1:(k + 1) * ne1].min() for k in range(ni)]), win=np.array(r["win"]), dt=r["dt"], sub=r["sub"],
                        wall=r["wall"], nsub=r["nsub"], tips=meta["tips"], axes=meta["axes"], f0=f0s, i0=i0, i1=i1, take=meta["take"], poke=meta["poke"], pose_R=meta["pose_R"], pose_p=meta["pose_p"], H=R.H, RAD=R.RAD,
                        cands=json.dumps(cands), meta=json.dumps({k: v for k, v in meta.items() if not isinstance(v, np.ndarray)}, default=float))


def save_take_compact(r, s, js, fn, cands, n):
    """All instances of a continuous take run: forces, poses, energies, added mass, floor records; per poke the positions at the deepest
    frame, per-frame minimum J and inverted volume, and the fitted data pose of the poke."""
    ni = len(r["nidx"]); w0, w1 = r["win"]; ne1 = len(R.T9); vol0 = R.sim9.vol; f0 = s["f0"]; per = {}
    for j in js:
        i0, i1 = s["runs"][j]; p = s["pnum"][j]; fr = np.arange(i0, i1 + 1); kdi = i0 + int(np.argmin(s["tips"][fr - f0, 2]))
        per[f"Xkd_p{p}"] = np.stack([r["Xw"][kdi - f0 - w0][r["nidx"][k]] - r["off"][k] for k in range(ni)]).astype(np.float32)
        rows = np.arange(max(i0 - f0, w0), i1 - f0 + 1) - w0
        J = [r["JF"][rows][:, k * ne1:(k + 1) * ne1] for k in range(ni)]
        per[f"jmin_p{p}"] = np.stack([Jk.min(1) for Jk in J]); per[f"inv_p{p}"] = np.stack([(vol0[None] * (Jk < 0)).sum(1) for Jk in J])
        per[f"poseR_p{p}"] = np.asarray(s["poses"][j][0]); per[f"posep_p{p}"] = np.asarray(s["poses"][j][1])
    np.savez_compressed(fn, F=r["F"], R=r["R"], c=r["c"], erec=r["erec"], madd_frac=r["madd_frac"], recf=r["recf"], rec=r["rec"], win=np.array(r["win"]),
                        tips=s["tips"], axes=s["axes"], f0=f0, take=n, pnum=np.array(s["pnum"]), runs=np.array(s["runs"]), js=np.array(js), H=R.H, RAD=R.RAD,
                        dt=r["dt"], sub=r["sub"], wall=r["wall"], nsub=r["nsub"], cands=json.dumps(cands), failed=r["failed"], **per)


def mats_of(names, hmu=MU0):
    return [dict(hmu=hmu, ha=REF[nm]["ha"], g=REF[nm]["g"]) for nm in names]


# ------------------------------------------------------------------------------------------------------------------------------------ bench
if MODE == "bench":
    s = setup(1); X1 = s["X0"]; tips = np.repeat(s["tips"][:1], 2, 0); axes = np.repeat(s["axes"][:1], 2, 0); out = []
    cfgs = [("v3_mat0_NH", 1, dict(mat=0)), ("v3_mat1_f64", 1, dict(mat=1)), ("v3_mat2_f32", 1, dict(mat=2)), ("v3_mat3_mix", 1, dict(mat=3)),
            ("v3_mat2_ms", 1, dict(mat=2, dt_target=1e-5)), ("v3_mat2_x2", 2, dict(mat=2)), ("v3_mat2_x4", 4, dict(mat=2)), ("v3_mat2_x9", 9, dict(mat=2)),
            ("v3_mat1_x2", 2, dict(mat=1))]
    for nm, n, m in [("warm", 1, dict(mat=2))] + cfgs:
        mats = mats_of(["hf8_g3"] * n); kw = dict(m)
        if "dt_target" not in kw:
            kw["dt_fixed"] = 1e-5
        if kw["mat"] == 0:
            kw.update(E=E0, nu=NU)
        wp.synchronize(); r = run_batch(X1, tips, axes, mats, kw, settle=0.0); wp.synchronize()
        e = dict(cfg=nm, n_inst=n, substeps=r["nsub"], wall_s=r["wall"], ms_per_substep=1e3 * r["wall"] / r["nsub"], ms_per_substep_per_inst=1e3 * r["wall"] / r["nsub"] / n)
        if nm != "warm":
            out.append(e)
        print(e, flush=True)
    # stage 2 kernels (reference implementation), same step
    t = time.time(); a = S2V.run_poke_v2(R.sim9, 2 * MU0, 0.0, [(0.3, 0.003), (0.3, 0.3)], X1, tips, axes, settle=0.0, dt=1e-5, cmode=1, kA=KA, mat=1, hmu=MU0, ha=8.0)
    wp.synchronize(); sec = time.time() - t; e = dict(cfg="v2_mat1_f64", n_inst=1, substeps=a["sub"], wall_s=sec, ms_per_substep=1e3 * sec / a["sub"]); out.append(e); print(e)
    jdump(dict(rows=out, NHDT=NHDT, DT_T=DT_T, tets=len(R.T9), nodes=len(R.V9), device=str(wp.get_device(R.DEV))), f"{OUT}/bench.json")

# ------------------------------------------------------------------------------------------------------------------------------------ 3A
elif MODE == "3a":
    vname = sys.argv[2]; cases = sys.argv[3:] or list(REF); meth = VARIANTS[vname]
    s = setup(1); i0, i1 = s["runs"][s["pnum"].index(3)]; w0, w1 = i0 - s["f0"], i1 - s["f0"]; n_run = min(len(s["tips"]), w1 + 6)
    for cs in cases:
        fn = f"{OUT}/3a_{vname}_{cs}.npz"
        if os.path.exists(fn):
            continue
        r = run_batch(s["X0"], s["tips"], s["axes"], mats_of([cs]), meth, anchors=s["anchors"], win=(w0, w1), n_run=n_run, keep_anchor=True)
        meta = dict(f0=s["f0"], i0=i0, i1=i1, lift=s["lift"], tips=s["tips"], axes=s["axes"], variant=vname, case=cs, method=meth)
        save_inst(r, 0, fn, meta)
        np.savez_compressed(f"{OUT}/anc_3a_{vname}_{cs}.npz", **{f"k{k}": X for k, X in r["Xanc"].items()})
        L = slice(w0, w1 + 1); ef = r["erec"][0]; Fz = r["F"][0, :, 2]
        log("runs_3a", dict(variant=vname, case=cs, wall_s=r["wall"], nsub=r["nsub"], dt=r["dt"], sub=r["sub"], sub_needed_max=r["sub_needed_max"],
                            peak=float(Fz[L].max()), madd_max=float(r["madd_frac"][0].max()), jmin=float(r["jrun"].min()), method=meth))

# ------------------------------------------------------------------------------------------------------------------------------------ 3A segments
elif MODE == "seg":
    vname = sys.argv[2]; meth = VARIANTS[vname]; s = setup(1); j = s["pnum"].index(3); cs = ["hf8_g3", "hf8_g0"]
    X1 = start_state(1, j, f"{OUT}/anc_3a_{vname}_hf8_g3.npz")
    r, meta = run_segment(1, j, mats_of(cs), meth, X1)
    for k, c in enumerate(cs):
        save_inst(r, k, f"{OUT}/seg_{vname}_{c}.npz", dict(meta, case=c))
    log("runs_seg", dict(variant=vname, cases=cs, wall_s=r["wall"], nsub=r["nsub"], n_inst=len(cs), peaks=r["F"][:, :, 2].max(1).tolist()))

# ------------------------------------------------------------------------------------------------------------------------------------ 3B (b)
elif MODE == "3b":
    vname = sys.argv[2]; meth = VARIANTS[vname]; s = setup(1); j = s["pnum"].index(3); cs = ["hf8_g3", "hf8_g0"]
    X1 = start_state(1, j, f"{OUT}/anc_3a_{vname}_hf8_g3.npz")
    for dz in (1.75e-3, 3.5e-3):
        tag = f"{int(round(dz * 1e5)):03d}"
        if os.path.exists(f"{OUT}/3b_s{tag}_{cs[0]}.npz"):
            continue
        r, meta = run_segment(1, j, mats_of(cs), meth, X1, dz=dz)
        for k, c in enumerate(cs):
            save_inst(r, k, f"{OUT}/3b_s{tag}_{c}.npz", dict(meta, case=c))
        log("runs_3b", dict(variant=vname, dz_mm=1e3 * dz, wall_s=r["wall"], nsub=r["nsub"], peaks=r["F"][:, :, 2].max(1).tolist()))

# ------------------------------------------------------------------------------------------------------------------------------------ anchored start states
elif MODE == "anc":
    n = int(sys.argv[2]); vname = sys.argv[3]; meth = VARIANTS[vname]; s = setup(n); fn = f"{OUT}/anc_T{n}_{vname}.npz"
    if not os.path.exists(fn):
        r = run_batch(s["X0"], s["tips"], s["axes"], mats_of(["hf8_g3"]), meth, anchors=s["anchors"], keep_anchor=True)
        np.savez_compressed(fn, F=r["F"][0], R=r["R"][0], c=r["c"][0], **{f"k{k}": X for k, X in r["Xanc"].items()})
        log("runs_anc", dict(take=n, variant=vname, wall_s=r["wall"], nsub=r["nsub"], frames=r["nf"], pokes=s["pnum"], runs=s["runs"], f0=s["f0"],
                             anchors={str(k): v[0] for k, v in r["anchors"].items()}))

# ------------------------------------------------------------------------------------------------------------------------------------ 3C grids
elif MODE == "grid":
    gname, n, vname = sys.argv[2], int(sys.argv[3]), sys.argv[4]; meth = VARIANTS[vname]; s = setup(n)
    spec = json.load(open(f"{OUT}/grid_{gname}.json")); cands = spec["cands"]; taus = tuple(spec.get("taus", TAUS))
    mats = [dict(hmu=c["hmu"], ha=c["ha"], g=[c.get("g1", 0.3), c["g2"]]) for c in cands]
    for j, p in enumerate(s["pnum"]):
        if (n, p) in EXCL or (spec.get("pokes") and f"T{n}p{p}" not in spec["pokes"]):
            continue
        fn = f"{OUT}/g_{gname}_T{n}p{p}.npz"
        if os.path.exists(fn):
            continue
        X1 = start_state(n, j, f"{OUT}/anc_T{n}_{vname}.npz")
        r, meta = run_segment(n, j, mats, meth, X1, dz=spec.get("dz", 0.0), taus=taus)
        save_compact(r, meta, fn, cands)
        log("runs_grid", dict(grid=gname, take=n, poke=p, n_inst=len(mats), wall_s=r["wall"], nsub=r["nsub"], dt=r["dt"], madd_max=float(r["madd_frac"].max()),
                              peaks=r["F"][:, :, 2].max(1).round(2).tolist()))

# ------------------------------------------------------------------------------------------------------------------------------------ 3C grids, continuous takes
elif MODE == "gridc":
    gname, n, vname = sys.argv[2], int(sys.argv[3]), sys.argv[4]; meth = VARIANTS[vname]; s = setup(n); fn = f"{OUT}/gc_{gname}_T{n}.npz"
    spec = json.load(open(f"{OUT}/grid_{gname}.json")); cands = spec["cands"]; taus = tuple(spec.get("taus", TAUS))
    js = [j for j, p in enumerate(s["pnum"]) if (n, p) not in EXCL and (not spec.get("pokes") or f"T{n}p{p}" in spec["pokes"])]
    if js and not os.path.exists(fn):
        mats = [dict(hmu=c["hmu"], ha=c["ha"], g=[c.get("g1", 0.3), c["g2"]]) for c in cands]; f0 = s["f0"]; runs = s["runs"]
        w0 = max(1, runs[min(js)][0] - f0); w1 = runs[max(js)][1] - f0; n_run = min(len(s["tips"]), w1 + 7)
        r = run_batch(s["X0"], s["tips"], s["axes"], mats, meth, anchors=s["anchors"], win=(w0, w1), n_run=n_run, dz=spec.get("dz", 0.0), taus=taus)
        save_take_compact(r, s, js, fn, cands, n)
        log("runs_gridc", dict(grid=gname, take=n, pokes=[s["pnum"][j] for j in js], n_inst=len(mats), frames=r["nf"], wall_s=r["wall"], nsub=r["nsub"], dt=r["dt"],
                               madd_max=float(np.nanmax(r["madd_frac"])), failed=r["failed"].tolist(), anchors_yaw=[[e.get("yaw_deg") for e in v] for v in r["anchors"].values()]))

# ------------------------------------------------------------------------------------------------------------------------------------ 3B (b), continuous
elif MODE == "3bc":
    vname = sys.argv[2]; meth = VARIANTS[vname]; cs = ["hf8_g3", "hf8_g0"]
    s = setup(1); i0, i1 = s["runs"][s["pnum"].index(3)]; w0, w1 = i0 - s["f0"], i1 - s["f0"]; n_run = min(len(s["tips"]), w1 + 6)
    for dz in (1.75e-3, 3.5e-3):
        tag = f"{int(round(dz * 1e5)):03d}"
        if os.path.exists(f"{OUT}/3bc_s{tag}_{cs[0]}.npz"):
            continue
        r = run_batch(s["X0"], s["tips"], s["axes"], mats_of(cs), meth, anchors=s["anchors"], win=(w0, w1), n_run=n_run, dz=dz)
        for k, c in enumerate(cs):
            save_inst(r, k, f"{OUT}/3bc_s{tag}_{c}.npz", dict(f0=s["f0"], i0=i0, i1=i1, lift=s["lift"], tips=s["tips"], axes=s["axes"], case=c, dz=dz, method=meth))
        log("runs_3bc", dict(variant=vname, dz_mm=1e3 * dz, wall_s=r["wall"], nsub=r["nsub"], peaks=r["F"][:, w0:w1 + 1, 2].max(1).tolist()))

# ------------------------------------------------------------------------------------------------------------------------------------ 3D drops
elif MODE == "drop":
    import drop_sim as DS
    tag = sys.argv[2]; spec = json.load(open(f"{OUT}/drop_{tag}.json")); dp = R.drop_problem(); kA = KA                                       # 2B baseline: k_A x 1
    MESH = {}
    for c in spec["cases"]:
        fn = f"{OUT}/dr_{tag}_{c['name']}.npz"
        if os.path.exists(fn):
            continue
        key = c.get("mesh") or f"L{1e3 * c['L']:.1f}_r{1e3 * c['r']:.1f}"
        if key not in MESH:
            if key == "u9":
                MESH[key] = (R.V9, R.T9, R.tri9, R.H, R.RAD, {})
            else:
                mf = f"{OUT}/mesh_{key}.npz"
                if not os.path.exists(mf):
                    h = np.full(3, 0.5 * c["L"]) if "L" in c else np.asarray(c["h"], float); V, T, tri, info = DS.make_mesh(h, c["r"], 0.009)
                    np.savez_compressed(mf, V=V, T=T, tri=tri, H=h, RAD=c["r"], info=json.dumps(info))
                M = np.load(mf); MESH[key] = (M["V"], M["T"], M["tri"], M["H"], float(M["RAD"]), json.loads(str(M["info"])))
        V, T, tri, Hm, RADm, info = MESH[key]; ds = DS.DropSim(V, T, 0.140, device=R.DEV, tri=tri)
        i = c["drop"] - 1; st = dict(dp.start[i]); nf = dp.n_frames(i, full=True); mu0 = c["mu_eq"] / (1.0 - c["g1"]); terms = [(c["g1"], 0.003), (c["g2"], 0.3)]
        dt = min(0.4 * ds.dt_stable(E0, NU), S2V.contact_dt(ds, kA)[0], R.DT9); t0 = time.time()
        r = S2V.run_drop_v2(ds, 2 * mu0, 0.0, terms, c["mu_f"], st["c"], st["R"], st["v"], st["w"], nf, z_floor=st["zf"], g_eff=dp.g_eff, kdrag=dp.k, dt=dt, cmode=1,
                            kA=kA, zeta=ZETA, mat=1, hmu=mu0, ha=c["ha"], sub_cap=8)
        sec = time.time() - t0; m = ds.masses(); X = r["x"]; Rr = np.zeros((nf, 3, 3)); cc = np.zeros((nf, 3))
        for k in range(nf):
            Rr[k], cc[k] = R.SV.rigid(X[k].astype(float), m, V)
        rc = r["rec"]; on = np.where(rc[:, 12] > 0)[0]; lo = max(int(on[0]) - 200, 0) if len(on) else 0; kpk = 1 + int(np.argmax(rc[:, 0])) // r["sub"]
        np.savez_compressed(fn, R=Rr, c=cc, rec_lo=lo, rec=rc[lo:], dts=r["dts"][lo:], sub=r["sub"], dt=r["dt"], M=r["M"], Xpk=X[min(kpk, nf - 1)], kpk=kpk, jrun=r["jrun"],
                            V=V, T=T, tri=tri, H=Hm, RAD=RADm, j0=st["j0"], zf=st["zf"], start_R=st["R"], kA=kA, case=json.dumps(c), Ib=ds.inertia())
        log("runs_drop", dict(tag=tag, case=c, sec=sec, dt=r["dt"], sub=r["sub"], sub_needed_max=int(r["sub_needed_max"]), jmin=float(r["jrun"].min()), nodes=len(V),
                              mesh_info=info))

# ------------------------------------------------------------------------------------------------------------------------------------ T1 poke 3 regression runs
elif MODE == "reg":
    tag = sys.argv[2]; vname = sys.argv[3] if len(sys.argv) > 3 else "a3"; spec = json.load(open(f"{OUT}/reg_{tag}.json")); meth = VARIANTS[vname]
    mats = [dict(hmu=c["hmu"], ha=c["ha"], g=[c["g1"], c["g2"]]) for c in spec["cands"]]
    if spec.get("mesh"):                                                                               # another dice geometry (3D.2): its own mesh and start state
        M = np.load(f"{OUT}/mesh_{spec['mesh']}.npz"); V1, T1, tri1 = M["V"], M["T"], M["tri"]; s = R.setup_take(1, V1)
        n = len(mats); Vb, Tb, trib, ni, ti, off = S3V.make_batch(V1, T1, tri1, n)
        sim = US.UniSim(Vb, Tb, 0.140 * n, device=R.DEV, tri=trib); X0 = np.concatenate([s["X0"] + off[k] for k in range(n)])
    else:
        s = setup(1); V1, T1, tri1 = R.V9, R.T9, R.tri9
    i0, i1 = s["runs"][s["pnum"].index(3)]; w0, w1 = i0 - s["f0"], i1 - s["f0"]; n_run = min(len(s["tips"]), w1 + 6)
    if spec.get("mesh"):
        kw = dict(meth); mat = kw.pop("mat", 2)
        r = S3V.run_poke_v3(sim, X0, s["tips"], s["axes"], V1=V1, n_inst=n, tinst=ti, ninst=ni, off=off, mat=mat, hmu=[m["hmu"] for m in mats], ha=[m["ha"] for m in mats],
                            gterms=[m["g"] for m in mats], taus=TAUS, kA=KA, zeta=ZETA, settle=0.2, anchors=s["anchors"], win=(w0, w1), n_run=n_run, **kw)
    else:
        r = run_batch(s["X0"], s["tips"], s["axes"], mats, meth, anchors=s["anchors"], win=(w0, w1), n_run=n_run)
    ne1 = len(T1)
    for k, c in enumerate(spec["cands"]):
        ix = r["nidx"][k]; te = slice(k * ne1, (k + 1) * ne1); off_ = r["off"][k]
        np.savez_compressed(f"{OUT}/reg_{tag}_{c['tag']}.npz", F=r["F"][k], rec=r["rec"][k], recf=r["recf"][k], R=r["R"][k], c=r["c"][k], Xw=(r["Xw"][:, ix] - off_).astype(np.float32),
                            JF=r["JF"][:, te], jrun=r["jrun"][te], win=np.array(r["win"]), sub=r["sub"], dt=r["dt"], dt_frames=r["dt_frames"], kt_frames=r["kt_frames"],
                            sub_w=r["sub_w"], sub_needed_max=r["sub_needed_max"], sub_cap=r["sub_cap"], T=T1, tri=tri1, V=V1, erec=r["erec"][k], f0=s["f0"], i0=i0, i1=i1,
                            tips=s["tips"], axes=s["axes"], lift=s["lift"], cand=json.dumps(c))
    log("runs_reg", dict(tag=tag, n_inst=len(mats), wall_s=r["wall"], nsub=r["nsub"], peaks=r["F"][:, w0:w1 + 1, 2].max(1).tolist(), cands=spec["cands"]))

print("done", MODE, flush=True)
