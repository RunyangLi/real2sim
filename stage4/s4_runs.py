"""Stage 4 simulation runs (variant modules s4_var / s3_var; production code and stages 0-3 untouched). Products: ~/r2s_pokeflex/stage4/out
    python s4_runs.py mesh                         4A.3: mesh g4 (9 mm, fused rounded-box fit of out/geo4a3.json)
    python s4_runs.py reg41                        4B.1: T1 to poke 3 + 6 frames on u9, stage 3 best, s3_var kernel vs s4_var law 0
    python s4_runs.py take NAME TAKE [MESH]        continuous take, every candidate of out/spec_NAME.json as one instance (MESH: g4 default, or u9)
    python s4_runs.py drop NAME                    drops of out/dspec_NAME.json (s4_var.run_drop_v4, no acceleration)
Pokes: method a3 (float32 constitutive evaluation, selective mass scaling to the stage 3 target step), k_A, zeta of stage 2.
Table height: 0 for every take except T8, whose table is 4.27 mm above the take frame (stage 1, 1A.3); the body is lowered onto its table.
T6 and T7 are never loaded here.
"""
import os, sys, json, time, numpy as np
HOME = os.path.expanduser("~/r2s_pokeflex"); S4 = HOME + "/stage4"; OUT = S4 + "/out"; S3 = HOME + "/stage3"; S2 = HOME + "/stage2"; PH = HOME + "/phys"
os.makedirs(OUT, exist_ok=True)
MODE = sys.argv[1] if len(sys.argv) > 1 else "none"
_argv = sys.argv; sys.argv = ["s3_runs.py", "none"]; sys.path[:0] = [S4, S3, S2]
import s3_runs as R3                                                                                   # stage 3 helpers and constants (imports s2_runs as R3.R)
sys.argv = _argv
import warp as wp
import unified_sim as US
import drop_sim as DS
import s3_var as S3V
import s4_var as S4V
R = R3.R
KA, ZETA, DT_T, TAUS = R3.KA, R3.ZETA, R3.DT_T, R3.TAUS
DEV_TAKES = (1, 2, 3, 4, 5, 8); EXCL = {(3, 5)}; ZFLOOR = {8: 0.00427}
MU_S3 = 25570.70 / 0.6                                                                                  # stage 3 best, mu0 for g1 = 0.4 (mu_eq 25.57 kPa)
S3BEST = dict(tag="s3best", law=0, hmu=MU_S3, ha=12.5, g1=0.4, g2=0.05)


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


def tlog(line):
    open(f"{OUT}/timing.log", "a").write(line + "\n"); print(line, flush=True)


def mesh(key):
    if key == "u9":
        return R.V9, R.T9, R.tri9, np.asarray(R.H, float), float(R.RAD)
    M = np.load(f"{OUT}/mesh_{key}.npz"); return M["V"], M["T"], M["tri"], M["H"].astype(float), float(M["RAD"])


SIMS = {}


def batch_sim(key, n):
    if (key, n) not in SIMS:
        V, T, tri, H, RAD = mesh(key)
        Vb, Tb, trib, ni, ti, off = S3V.make_batch(V, T, tri, n)
        SIMS[(key, n)] = (US.UniSim(Vb, Tb, 0.140 * n, device=R.DEV, tri=trib), ti, ni, off)
    return SIMS[(key, n)]


def setup4(n, key):
    """s2_runs.setup_take with the pose fits made with this mesh's half sizes and edge radius, and the body set on its table (ZFLOOR)."""
    assert n in DEV_TAKES
    V, T, tri, H, RAD = mesh(key)
    tk = R.load_take(f"{PH}/takes/FoamDice_T{n}.npz"); pts = np.load(f"{PH}/takes/FoamDice_T{n}_frames.npz")["pts"].astype(float)
    runs = R.split_by_force(tk["F"][:, 2]); pnum = list(range(1, len(runs) + 1))
    if runs[0][0] == 0 and (tk["F"][0, 2] - np.median(tk["F"][:, 2]) > 2.0 or tk["tip"][0, 2] < tk["top"][0] + 0.002):
        runs.pop(0); pnum.pop(0)
    f0, f1 = runs[0][0], runs[-1][1]
    R0, p0, rms0, _ = R.DD.init_pose(pts[f0], H, RAD); poses = [(R0, p0, rms0)]
    for i0, _ in runs[1:]:
        Rr, p, r_, _ = R.DD.fit_pose(pts[i0], H, RAD, poses[-1][0], poses[-1][1]); poses.append((Rr, p, r_))
    zf = ZFLOOR.get(n, 0.0); X0 = V @ R0.T + p0; lift = zf - float(X0[:, 2].min()); X0[:, 2] += lift
    ax = tk["axis"] * np.sign(tk["axis"][:, 2:3]); ax = ax / np.linalg.norm(ax, axis=1, keepdims=True)
    anchors = {i0 - f0: poses[p][:2] for p, (i0, _) in enumerate(runs) if p > 0}
    return dict(tk=tk, pts=pts, runs=runs, pnum=pnum, f0=f0, f1=f1, X0=X0, lift=lift, tips=tk["tip"][f0:f1 + 1], axes=ax[f0:f1 + 1], anchors=anchors, poses=poses,
                zf=zf, V=V, T=T, H=H, RAD=RAD)


def mat_lists(mats):
    """Per-instance arrays for run_poke_v4 from candidate dicts (law 0: hmu = mu0, ha = alpha; law 1: hmu = sigma_p, ha = eps_p, rt = E_t / E0)."""
    L = dict(law=[int(m.get("law", 0)) for m in mats], hmu=[float(m["hmu"]) for m in mats], ha=[float(m["ha"]) for m in mats],
             eta=[float(m.get("eta", 0.0)) for m in mats], dd=[float(m.get("dd", 0.0)) for m in mats], hh=[float(m.get("hh", 1.0)) for m in mats],
             hs=[float(m.get("hs", 1.0)) for m in mats], gterms=[[float(m.get("g1", 0.4)), float(m.get("g2", 0.05))] for m in mats])
    L["et"] = [float(m.get("rt", 1.0)) * m["hmu"] * (1.0 / m["ha"] + m.get("eta", 0.0)) if int(m.get("law", 0)) == 1 else 0.0 for m in mats]
    return L


def run_batch4(key, X1, tips, axes, mats, anchors=None, win=None, n_run=None, zf=0.0, settle=0.2, V1=None):
    n = len(mats); sim, ti, ni, off = batch_sim(key, n); X0 = np.concatenate([X1 + off[k] for k in range(n)]); L = mat_lists(mats)
    return S4V.run_poke_v4(sim, X0, tips, axes, V1=V1, n_inst=n, tinst=ti, ninst=ni, off=off, mat=2, hmu=L["hmu"], ha=L["ha"], gterms=L["gterms"], taus=TAUS,
                           kA=KA, zeta=ZETA, settle=settle, anchors=anchors, win=win, n_run=n_run, z_floor=zf, dt_target=DT_T, law=L["law"], eta=L["eta"],
                           dd=L["dd"], et=L["et"], hh=L["hh"], hs=L["hs"])


def save_take4(r, s, js, fn, cands, n, key):
    """s3_runs.save_take_compact for any mesh: forces, poses, energies, added mass, floor records; per poke the positions at the deepest frame,
    per-frame minimum J and inverted volume, the fitted data pose of the poke; the mesh key, half sizes, edge radius and table height."""
    ni = len(r["nidx"]); w0, w1 = r["win"]; T = s["T"]; ne1 = len(T); f0 = s["f0"]; per = {}
    Xr = s["V"][T]; vol0 = np.abs(np.linalg.det(np.transpose(Xr[:, 1:] - Xr[:, :1], (0, 2, 1)))) / 6.0
    for j in js:
        i0, i1 = s["runs"][j]; p = s["pnum"][j]; fr = np.arange(i0, i1 + 1); kdi = i0 + int(np.argmin(s["tips"][fr - f0, 2]))
        per[f"Xkd_p{p}"] = np.stack([r["Xw"][kdi - f0 - w0][r["nidx"][k]] - r["off"][k] for k in range(ni)]).astype(np.float32)
        rows = np.arange(max(i0 - f0, w0), i1 - f0 + 1) - w0
        J = [r["JF"][rows][:, k * ne1:(k + 1) * ne1] for k in range(ni)]
        per[f"jmin_p{p}"] = np.stack([Jk.min(1) for Jk in J]); per[f"inv_p{p}"] = np.stack([(vol0[None] * (Jk < 0)).sum(1) for Jk in J])
        per[f"poseR_p{p}"] = np.asarray(s["poses"][j][0]); per[f"posep_p{p}"] = np.asarray(s["poses"][j][1])
    np.savez_compressed(fn, F=r["F"], R=r["R"], c=r["c"], erec=r["erec"], madd_frac=r["madd_frac"], recf=r["recf"], rec=r["rec"], win=np.array(r["win"]),
                        tips=s["tips"], axes=s["axes"], f0=f0, take=n, pnum=np.array(s["pnum"]), runs=np.array(s["runs"]), js=np.array(js), H=s["H"], RAD=s["RAD"],
                        zf=s["zf"], mesh=key, dt=r["dt"], sub=r["sub"], wall=r["wall"], nsub=r["nsub"], cands=json.dumps(cands), failed=r["failed"], **per)


# ------------------------------------------------------------------------------------------------------------------------------------ mesh g4
if MODE == "mesh":
    G = json.load(open(f"{OUT}/geo4a3.json")); H = 0.5e-3 * np.asarray(G["L_mm"], float); RADg = 1e-3 * float(G["r_mm"])
    V, T, tri, info = DS.make_mesh(H, RADg, 0.009); Xr = V[T]; vol = np.abs(np.linalg.det(np.transpose(Xr[:, 1:] - Xr[:, :1], (0, 2, 1)))).sum() / 6.0
    np.savez_compressed(f"{OUT}/mesh_g4.npz", V=V, T=T, tri=tri, H=H, RAD=RADg, info=json.dumps(info))
    sim = US.UniSim(V, T, 0.140, device=R.DEV, tri=tri)
    e = dict(nodes=len(V), tets=len(T), tris=len(tri), H_mm=(1e3 * H).tolist(), RAD_mm=1e3 * RADg, volume_L=1e3 * vol, density=0.140 / vol, info=info,
             contact_dt=S3V.S2V.contact_dt(sim, KA)[0] if hasattr(S3V, "S2V") else None, extent_mm=(1e3 * (V.max(0) - V.min(0))).tolist())
    jdump(e, f"{OUT}/mesh_g4.json"); print(e)

# ------------------------------------------------------------------------------------------------------------------------------------ 4B.1 regression
elif MODE == "reg41":
    s = R3.setup(1); i0, i1 = s["runs"][s["pnum"].index(3)]; w0, w1 = i0 - s["f0"], i1 - s["f0"]; n_run = min(len(s["tips"]), w1 + 6); t0 = time.time()
    mats3 = [dict(hmu=MU_S3, ha=12.5, g=[0.4, 0.05])]
    r3 = R3.run_batch(s["X0"], s["tips"], s["axes"], mats3, R3.VARIANTS["a3"], anchors=s["anchors"], win=(w0, w1), n_run=n_run)
    meta = dict(f0=s["f0"], i0=i0, i1=i1, lift=s["lift"], tips=s["tips"], axes=s["axes"], case="s3best", method=R3.VARIANTS["a3"])
    R3.OUT = OUT; R3.save_inst(r3, 0, f"{OUT}/reg41_v3.npz", meta)
    r4 = run_batch4("u9", s["X0"], s["tips"], s["axes"], [S3BEST], anchors=s["anchors"], win=(w0, w1), n_run=n_run, V1=R.V9)
    R3.save_inst(r4, 0, f"{OUT}/reg41_v4.npz", meta)
    print("peaks v3 / v4", r3["F"][0, w0:w1 + 1, 2].max(), r4["F"][0, w0:w1 + 1, 2].max(), "max |dF|", np.abs(r3["F"] - r4["F"]).max(), "max |dX|", np.abs(r3["Xw"] - r4["Xw"]).max())
    tlog(f"s4_runs.py reg41 | {time.time() - t0:.0f} s | rc=0 | {time.strftime('%H:%M')}")

# ------------------------------------------------------------------------------------------------------------------------------------ continuous takes
elif MODE == "take":
    name, n = sys.argv[2], int(sys.argv[3]); key = sys.argv[4] if len(sys.argv) > 4 else "g4"; fn = f"{OUT}/tk_{name}_T{n}.npz"
    spec = json.load(open(f"{OUT}/spec_{name}.json")); cands = spec["cands"]
    if not os.path.exists(fn):
        s = setup4(n, key); js = [j for j, p in enumerate(s["pnum"]) if (n, p) not in EXCL]; f0 = s["f0"]; runs = s["runs"]; t0 = time.time()
        w0 = max(1, runs[min(js)][0] - f0); w1 = runs[max(js)][1] - f0; n_run = min(len(s["tips"]), w1 + 7)
        r = run_batch4(key, s["X0"], s["tips"], s["axes"], cands, anchors=s["anchors"], win=(w0, w1), n_run=n_run, zf=s["zf"], V1=s["V"])
        save_take4(r, s, js, fn, cands, n, key)
        tlog(f"s4_runs.py take {name} {n} {key} | {time.time() - t0:.0f} s | n_inst {len(cands)} | failed {r['failed'].tolist()} | madd {float(np.nanmax(r['madd_frac'])):.4f} | {time.strftime('%H:%M')}")

# ------------------------------------------------------------------------------------------------------------------------------------ drops
elif MODE == "drop":
    name = sys.argv[2]; spec = json.load(open(f"{OUT}/dspec_{name}.json")); dp = R.drop_problem(); MESHC = {}
    PK = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)                        # part k of K (parallel processes on one GPU)
    for ci, c in enumerate(spec["cases"]):
        fn = f"{OUT}/dr_{name}_{c['name']}.npz"
        if ci % PK[1] != PK[0] or os.path.exists(fn):
            continue
        key = c.get("mesh", "g4")
        if key not in MESHC:
            if key in ("g4", "u9"):
                V, T, tri, Hm, RADm = mesh(key)
            else:                                                                                        # perturbed geometry: half sizes and radius in the key file
                mf = f"{OUT}/mesh_{key}.npz"
                if not os.path.exists(mf):
                    Vt, Tt, trit, info = DS.make_mesh(np.asarray(c["h"], float), float(c["r"]), 0.009)
                    np.savez_compressed(mf, V=Vt, T=Tt, tri=trit, H=np.asarray(c["h"], float), RAD=float(c["r"]), info=json.dumps(info))
                V, T, tri, Hm, RADm = mesh(key)
            MESHC[key] = (V, T, tri, Hm, RADm, DS.DropSim(V, T, 0.140, device=R.DEV, tri=tri))
        V, T, tri, Hm, RADm, ds = MESHC[key]
        i = c["drop"] - 1; st = dict(dp.start[i]); nf = dp.n_frames(i, full=True)
        Rs = np.asarray(st["R"], float)
        if c.get("rotvec"):                                                                              # initial attitude perturbation (world-frame rotation vector, rad)
            from scipy.spatial.transform import Rotation as Rot
            Rs = Rot.from_rotvec(c["rotvec"]).as_matrix() @ Rs
        law = int(c.get("law", 0)); E0c = 2 * c["hmu"] if law == 0 else c["hmu"] * (1.0 / c["ha"] + c.get("eta", 0.0))
        et = float(c.get("rt", 1.0)) * E0c if law == 1 else None
        terms = [(c["g1"], 0.003), (c["g2"], 0.3)]
        dt = min(0.4 * ds.dt_stable(max(R.E0, E0c), R.NU), S3V.S2V.contact_dt(ds, KA)[0], R.DT9); t0 = time.time()      # stage 4: step from the stiffer of E0 (stage 2) and the law's initial modulus
        r = S4V.run_drop_v4(ds, E0c, 0.0, terms, c["mu_f"], st["c"], Rs, st["v"], st["w"], nf, z_floor=st["zf"], g_eff=dp.g_eff, kdrag=dp.k, dt=dt, cmode=1,
                            kA=KA, zeta=ZETA, mat=1, hmu=c["hmu"], ha=c["ha"], sub_cap=8, law=law, eta=c.get("eta", 0.0), dd=c.get("dd", 0.0), et=et,
                            hh=c.get("hh", 1.0), hs=c.get("hs", 1.0))
        sec = time.time() - t0; m = ds.masses(); X = r["x"]; Rr = np.zeros((nf, 3, 3)); cc = np.zeros((nf, 3))
        for k in range(nf):
            Rr[k], cc[k] = R.SV.rigid(X[k].astype(float), m, V)
        rc = r["rec"]; on = np.where(rc[:, 12] > 0)[0]; lo = max(int(on[0]) - 200, 0) if len(on) else 0; kpk = 1 + int(np.argmax(rc[:, 0])) // r["sub"]
        np.savez_compressed(fn, R=Rr, c=cc, rec_lo=lo, rec=rc[lo:], dts=r["dts"][lo:], sub=r["sub"], dt=r["dt"], M=r["M"], Xpk=X[min(kpk, nf - 1)], kpk=kpk, jrun=r["jrun"],
                            V=V, T=T, tri=tri, H=Hm, RAD=RADm, j0=st["j0"], zf=st["zf"], start_R=Rs, kA=KA, case=json.dumps(c), Ib=ds.inertia())
        tlog(f"s4_runs.py drop {name} {c['name']} | {sec:.0f} s | sub {r['sub']} need {int(r['sub_needed_max'])} | jmin {float(r['jrun'].min()):.3f} | {time.strftime('%H:%M')}")
print("done", MODE, flush=True)
