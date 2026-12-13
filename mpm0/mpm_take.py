"""mpm0 take and drop runs on the g5 shape (solver mpm_core.py; protocol of stage4/s4_runs.setup4 + s4_var.run_poke_v4, read only).
    python mpm_take.py take NAME TAKE H_MM [CM] [PPC] [CCFL] [NRUN]   continuous poke take -> out/tk_NAME_T{n}.npz (keys of s4_runs.save_take4, so
                                                                      stage5/s5_an.arch5 reads it) and out/tk_NAME_T{n}_ext.npz (energy ledger, fracture, forces)
    python mpm_take.py drop NAME H_MM [CM] [CCFL]                     D1 with the stage 4 material at g1 0.40 and 0.20 (two instances)
                                                                      -> out/dr_NAME_*.npz (keys the stage 3 drop accounting reads) + ledger
TAKE must be a development take (1-5, 8); T6 and T7 are refused by s4_runs.setup4 and never loaded.
"""
import os, sys, json, time, math, numpy as np
import mpm_core as M

HOME = os.path.expanduser("~/r2s_pokeflex"); OUT = HOME + "/mpm0/out"; os.makedirs(OUT, exist_ok=True)
MODE = sys.argv[1] if len(sys.argv) > 1 else "none"
M1 = dict(tag="M1", law=1, hmu=6380.0, ha=0.04, eta=1.0, dd=1.0, rt=1.0, hh=0.6, hs=4.0, g1=0.40, g2=0.0)


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


def tlog(line):
    open(f"{OUT}/timing.log", "a").write(line + "\n"); print(line, flush=True)


def mat_of(c):
    return dict(sp=float(c["hmu"]), ep=float(c["ha"]), eta=float(c.get("eta", 0.0)), dd=float(c.get("dd", 0.0)), rt=float(c.get("rt", 1.0)), hh=float(c.get("hh", 1.0)),
                hs=float(c.get("hs", 1.0)), g1=float(c.get("g1", 0.0)), g2=float(c.get("g2", 0.0)))


def stage5():
    _argv = sys.argv; sys.argv = ["s5_runs.py", "none"]; sys.path[:0] = [HOME + "/stage5"]
    import s5_runs as R5
    sys.argv = _argv; return R5


def fake_setup():
    """Synthetic take for local smoke tests only (no data): 60 mm cube-like g5 shape scaled down, one shallow poke and an anchor."""
    H = np.array([0.03, 0.03, 0.03]); nf = 16; tips = np.tile([0.0, 0.0, 0.07], (nf, 1)); tips[:, 2] = 0.07 - 0.02 * np.sin(np.linspace(0, np.pi, nf)) ** 2 * 1.0
    axes = np.tile([0.0, 0.0, 1.0], (nf, 1)); R0 = np.eye(3); p0 = np.array([0.0, 0.0, 0.03]); V = np.array([[0.0, 0.0, 0.03], [0.01, 0.0, 0.03], [0.0, 0.01, 0.03], [0.02, 0.02, 0.0]])
    return dict(tips=tips, axes=axes, anchors={8: (R0, p0)}, poses=[(R0, p0, 0.0)] * 2, zf=0.0, lift=0.0, V=V, T=np.zeros((1, 4), int), H=H, RAD=0.02, P=4.0, runs=[(0, 7), (8, 15)],
                pnum=[1, 2], f0=0, f1=nf - 1, fake=True)


def run_take(name, n, h, cm=2, ppc=2, ccfl=0.3, n_run=None, cands=None, fake=False):
    if fake:
        s = fake_setup(); Pexp = s["P"]; TAUS = (0.003, 0.3); KA = 1.2e8; EXCL = set()
    else:
        R5 = stage5(); R4 = R5.R4; s = R4.setup4(n, "g5"); Pexp = R5.P_EXP[0]; TAUS = R4.TAUS; KA = R4.KA; EXCL = R4.EXCL
    if cands is None:
        try:
            cands = [json.load(open(HOME + "/stage5/out/spec_b5L9.json"))["cands"][0]]
        except Exception:
            cands = [M1]
    ni = len(cands); H = np.asarray(s["H"], float); RAD = float(s["RAD"]); R0, p0 = np.asarray(s["poses"][0][0], float), np.asarray(s["poses"][0][1], float)
    t0 = time.time(); S = M.sample_shape(H, RAD, Pexp, h / ppc); vref = M.shape_volume(H, RAD, Pexp, 300)
    parts = M.make_parts(S, R0, p0 + np.array([0.0, 0.0, s["lift"]]), ni); X = parts["x"]
    sim = M.MPM(h, parts, [mat_of(c) for c in cands], [dict(mu_f=0.3, mu_end=0.5, mu_side=0.0, cmf=cm, cms=cm, g=(0.0, 0.0, -9.81))] * ni, taus=TAUS, kA=KA, ccfl=ccfl,
                rad=0.010, length=0.19, ext=(X.max(0) - X.min(0)) + np.array([0.05, 0.05, 0.03]), mass_scaling=True, vmax=1.0)
    sim.zf = float(s["zf"]); tips = np.asarray(s["tips"], float); axes = np.asarray(s["axes"], float); runs = s["runs"]; pnum = s["pnum"]; f0 = s["f0"]
    js = [j for j, p in enumerate(pnum) if (n, p) not in EXCL]; w0 = max(1, runs[min(js)][0] - f0); w1 = runs[max(js)][1] - f0
    nf = min(len(tips), w1 + 7) if n_run is None else min(len(tips), n_run); fps = 30.0; N1 = parts["n1"]
    from scipy.spatial import cKDTree
    V = np.asarray(s["V"], float); jn = cKDTree(S["X"]).query(V)[1]; refv = (V - S["X"][jn]) @ R0.T                # mesh node -> nearest particle (reference offsets)
    kdeep = {}
    for j in js:
        i0, i1 = runs[j]; fr = np.arange(i0, i1 + 1); kdeep[int(i0 + np.argmin(tips[fr - f0, 2]) - f0)] = pnum[j]
    t_setup = time.time() - t0; t1 = time.time()
    sim.advance(0.2, tips[0], tips[0], axes[0], axes[0], damp=30.0); sim.take_forces(); st = sim.state(full=True)
    F = np.zeros((ni, nf, 3)); Fsp = np.zeros((ni, nf, 5, 3)); Rf = np.zeros((ni, nf, 3, 3)); Cf = np.zeros((ni, nf, 3)); erec = np.zeros((ni, nf, 2)); MADD = np.zeros((ni, nf))
    JM = np.full((ni, nf), np.nan); INV = np.zeros((ni, nf)); EXT = {k: np.zeros((ni, nf)) for k in ("e_el", "e_pen", "w_int", "w_red", "ke", "dmax", "n_frac", "cmax", "work_stick", "comz")}
    LG = np.zeros((ni, nf, 4)); NS = np.zeros(nf); FAIL = np.full(ni, -1); per = {}; anc = {}; frac = None; nfmax = -1
    for kk in range(ni):
        Rf[kk, 0], Cf[kk, 0] = sim.rigid_pose(st[kk]["X"], kk)
    settle = dict(ke=[o["ke"] for o in st], madd=[o["madd"] for o in st], jmin=[o["jmin"] for o in st], comz=[o["com"][2] for o in st])
    try:
        for k in range(1, nf):
            NS[k] = sim.advance(1.0 / fps, tips[k - 1], tips[k], axes[k - 1], axes[k]); f = sim.take_forces()
            if s["anchors"] and k in s["anchors"]:
                anc[k] = sim.anchor(*s["anchors"][k])
            st = sim.state(full=True); F[:, k] = f[:, 0] + f[:, 1]; Fsp[:, k] = f
            for kk in range(ni):
                o = st[kk]; Rf[kk, k], Cf[kk, k] = sim.rigid_pose(o["X"], kk); erec[kk, k] = (o["e_ka"], o["ke"]); MADD[kk, k] = o["madd"]; JM[kk, k] = o["jmin"]; INV[kk, k] = o["inv_vol"]
                LG[kk, k] = o["lg"]
                for q in EXT:
                    EXT[q][kk, k] = o["com"][2] if q == "comz" else o[q]
            if k in kdeep:
                Fp = sim.F.numpy().astype(float); p = kdeep[k]
                per[f"Xkd_p{p}"] = np.stack([st[kk]["X"][jn] + np.einsum("nij,nj->ni", Fp[sim.idx[kk]][jn], refv) for kk in range(ni)]).astype(np.float32)
            nfr = int(max(o["n_frac"] for o in st))
            if nfr > nfmax and nfr > 0:
                nfmax = nfr; dm = sim.dmax.numpy()[sim.idx[0]]; ix = np.where(dm > h)[0]; frac = dict(frame=k, n=len(ix), body=S["X"][ix], world=st[0]["X"][ix], d=dm[ix])
    except FloatingPointError as e:
        FAIL[:] = k; print("FAILED at frame", k, repr(e)[:200], flush=True)
    wall = time.time() - t1
    if FAIL[0] < 0 and nf <= w1:
        FAIL[:] = nf  # truncated run (NRUN): later pokes are skipped by the archive readers
    for j in js:
        i0, i1 = runs[j]; p = pnum[j]; rows = np.arange(max(i0 - f0, w0), min(i1 - f0, nf - 1) + 1)
        per[f"jmin_p{p}"] = JM[:, rows]; per[f"inv_p{p}"] = INV[:, rows]; per[f"poseR_p{p}"] = np.asarray(s["poses"][j][0]); per[f"posep_p{p}"] = np.asarray(s["poses"][j][1])
        per.setdefault(f"Xkd_p{p}", np.zeros((ni, len(V), 3), np.float32))
    fn = f"{OUT}/tk_{name}_T{n}.npz"; cl = [dict(c, tag=c.get("tag", f"c{k}")) for k, c in enumerate(cands)]
    np.savez_compressed(fn, F=F, R=Rf, c=Cf, erec=erec, madd_frac=MADD, recf=np.zeros((ni, nf, 7)), rec=np.zeros((ni, 1, 25)), win=np.array([w0, w1]), tips=tips, axes=axes, f0=f0, take=n,
                        pnum=np.array(pnum), runs=np.array(runs), js=np.array(js), H=H, RAD=RAD, zf=s["zf"], mesh="g5", dt=sim.dt0, sub=int(math.ceil(1.0 / fps / sim.dt0)),
                        wall=wall, nsub=sim.nstep, cands=json.dumps(cl), failed=FAIL, truncated=(nf if nf <= w1 else -1), **per)
    ex = dict(h=h, cm=cm, ppc=ppc, ccfl=ccfl, n_particles=N1, dims=np.array(sim.dims), vol=S["V"].sum(), vol_ref=vref, rho=sim.rho, c0=sim.c0, dt0=sim.dt0, t_setup=t_setup, wall=wall,
              steps=sim.nstep, nsteps_frame=NS, Fsplit=Fsp, lg=LG, settle=json.dumps(settle, default=float), anchors=json.dumps({str(a): b for a, b in anc.items()}, default=float),
              jmin=JM, inv=INV, **EXT)
    if frac is not None:
        ex.update(frac_frame=frac["frame"], frac_n=frac["n"], frac_body=frac["body"], frac_world=frac["world"], frac_d=frac["d"])
    np.savez_compressed(fn.replace(".npz", "_ext.npz"), **ex)
    tlog(f"mpm_take.py take {name} T{n} h {1e3 * h:.1f} cm {cm} ppc {ppc ** 3} ccfl {ccfl} | {wall:.0f} s (+{t_setup:.0f} s setup) | n {N1} x {ni} | steps {sim.nstep} | failed {FAIL.tolist()} | "
         f"madd {MADD.max():.4f} | jmin {np.nanmin(JM):.3f} | frac {int(EXT['n_frac'].max())} | {time.strftime('%H:%M')}")
    return fn


def run_drop(name, h, cm=2, ccfl=0.3, g1s=(0.40, 0.20), dtr=0.001, nfr=None, mu_f=0.6):
    import mpm_tests as MT
    st = MT.d1_state(); G5 = MT.G5; S = M.sample_shape(G5["H"], G5["r"], G5["p"], h / 2); ni = len(g1s); t0 = time.time()
    parts = M.make_parts(S, st["R"], st["c"], ni); x = parts["x"]; vel = st["v"] + np.cross(st["w"], x - st["c"]); Cm = np.tile(MT.skew(st["w"]), (len(x), 1, 1))
    mats = [dict(MT.MAT, g1=g) for g in g1s]
    sim = M.MPM(h, parts, mats, [dict(mu_f=mu_f, cmf=cm, cms=0, g=(0.0, 0.0, -st["g_eff"]))] * ni, ccfl=ccfl, ext=[0.30, 0.30, 0.30], mass_scaling=False, vmax=6.0)
    sim.zf = st["zf"]; sim.kdrag = st["k"]; sim.set_state(v=vel, C=Cm); sim.org_last = sim.org_np; nf = st["nf"] if nfr is None else nfr; nsb = int(round(1.0 / 60.0 / dtr)); dtb = 1.0 / 60.0 / nsb
    Rf = np.zeros((ni, nf, 3, 3)); Cf = np.zeros((ni, nf, 3)); rec = np.zeros((ni, (nf - 1) * nsb, 25)); led = []; Mt = 0.140; s0 = sim.state(full=True); jr = np.full(ni, 1e9)
    for kk in range(ni):
        Rf[kk, 0], Cf[kk, 0] = sim.rigid_pose(s0[kk]["X"], kk)
    row = 0
    for k in range(1, nf):
        for b in range(nsb):
            sim.advance(dtb, adapt=True); f = sim.take_forces(); ss = sim.state(full=(b == nsb - 1)); e = []
            for kk in range(ni):
                o = ss[kk]; fz = f[kk, 2, 2]; jr[kk] = min(jr[kk], o["jmin"])
                rec[kk, row, 0] = fz * dtb; rec[kk, row, 1:3] = f[kk, 2, :2] * dtb; rec[kk, row, 3:6] = (-f[kk, 3, 1] * dtb, f[kk, 3, 0] * dtb, sim.zf * fz * dtb)
                rec[kk, row, 6:9] = f[kk, 4] * dtb; rec[kk, row, 9:12] = Mt * o["com"]; rec[kk, row, 12] = 1.0 if fz > 0 else 0.0
                e.append([sim.t, o["ke"], o["e_el"], o["e_pen"], o["w_int"], o["w_red"], float(o["lg"][:2].sum()), Mt * st["g_eff"] * o["com"][2], fz, o["jmin"], o["cmax"], sim.dt, o["n_frac"]])
            led.append(e); row += 1
        for kk in range(ni):
            Rf[kk, k], Cf[kk, k] = sim.rigid_pose(ss[kk]["X"], kk)
    sec = time.time() - t0; led = np.array(led); Ib = MT.inertia(S, np.eye(3)); dts = np.full(rec.shape[1], dtb)
    for kk, g1 in enumerate(g1s):
        c = dict(MT.MAT, g1=g1, drop=1, mu_f=mu_f, name=f"g{int(round(100 * g1))}", law=1, hmu=MT.MAT["sp"], ha=MT.MAT["ep"], mesh=f"mpm{1e3 * h:.0f}")
        np.savez_compressed(f"{OUT}/dr_{name}_{c['name']}.npz", R=Rf[kk], c=Cf[kk], rec_lo=0, rec=rec[kk], dts=dts, sub=nsb, dt=dtb, M=Mt, jrun=np.array([jr[kk]]), H=G5["H"], RAD=G5["r"],
                            P=G5["p"], mesh=f"mpm{1e3 * h:.0f}", j0=st["j0"], zf=st["zf"], start_R=st["R"], kA=sim.kA, case=json.dumps(c), Ib=Ib, ledger=led[:, kk],
                            ledger_cols=json.dumps(["t", "ke", "e_el", "e_pen", "w_int", "w_red", "fric", "pot", "Fz", "jmin", "cmax", "dt", "n_frac"]), h=h, cm=cm, ccfl=ccfl, sec=sec, steps=sim.nstep)
    tlog(f"mpm_take.py drop {name} h {1e3 * h:.1f} cm {cm} ccfl {ccfl} | {sec:.0f} s | n {parts['n1']} x {ni} | steps {sim.nstep} | jmin {jr.min():.3f} | {time.strftime('%H:%M')}")


if __name__ == "__main__":
    a = sys.argv[2:]
    if MODE == "take":
        name, n, h = a[0], int(a[1]), 1e-3 * float(a[2]); cm = int(a[3]) if len(a) > 3 else 2; ppc = int(a[4]) if len(a) > 4 else 2; cc = float(a[5]) if len(a) > 5 else 0.3
        run_take(name, n, h, cm, ppc, cc, int(a[6]) if len(a) > 6 else None)
    elif MODE == "faketake":
        run_take("fake", 1, 1e-3 * float(a[0]), int(a[1]) if len(a) > 1 else 2, fake=True, cands=[M1])
    elif MODE == "drop":
        run_drop(a[0], 1e-3 * float(a[1]), int(a[2]) if len(a) > 2 else 2, float(a[3]) if len(a) > 3 else 0.3, nfr=int(a[4]) if len(a) > 4 else None)
    print("done", MODE, flush=True)
