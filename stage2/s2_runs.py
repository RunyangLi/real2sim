"""Stage 2 simulation runs (variant module s2_var; production code untouched). Products: ~/r2s_pokeflex/stage2/out
    python s2_runs.py verify          GPU identity: production kernels vs s2_var with every switch off (poke T1 12 frames, drop D1 15 frames)
    python s2_runs.py cal             2A.1: T1 poke 3 on the 9 mm mesh, production contact (reference) and per-area contact; k_A iterated on the
                                      maximum end-face penetration (target: peak within 0.5 %, penetration within 0.05 mm)
    python s2_runs.py conv            2A.2/2A.3: 9 / 4.5 / 3 mm x zeta {0, 0.2}, per-area contact
    python s2_runs.py block           2A.4: hard flat block (E x 100), flat landing, mu {0, 0.3, 1.0}, zeta {0, ZETA}
    python s2_runs.py d2tilt          2A.5(b): D2 baseline with the floor set to the measured normal (only if the angle exceeds 0.5 deg)
    python s2_runs.py drops [names]   2B: D1, D3 x mesh {u9, e45} x k_A {x1, x2} x mu {0.3, 0.6} + 2 elastic frictionless controls
    python s2_runs.py foam [names]    2C.2: T1 poke 3, 6 constitutive cases
    python s2_runs.py foamdrop NAME   2C.4: the hyperfoam case NAME on D1, D3 (2B baseline contact)
Settings chosen by 2A are read from out/choice2a.json (written by s2_an.py conv).
"""
import os, sys, json, time, numpy as np
PH = os.path.expanduser("~/r2s_pokeflex/phys"); S0 = os.path.expanduser("~/r2s_pokeflex/stage0"); S1 = os.path.expanduser("~/r2s_pokeflex/stage1")
S2 = os.path.expanduser("~/r2s_pokeflex/stage2"); OUT = S2 + "/out"; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, PH); sys.path.insert(0, S1); sys.path.insert(0, S2)
import drop_sim as DS, unified_sim as US, drop_data as DD, s1_var as SV, s2_var as S2V
from drop_eval import DropProblem
from poke_real import load_take
from poke_obj import split_by_force

E0, NU, TERMS = 63600.26, 0.1, [(0.3, 0.003), (0.3, 0.3)]
MU0 = E0 / (2 * (1 + NU))
MU9 = np.load(f"{PH}/takes/dice_mesh_u9.npz"); V9, T9, tri9, H, RAD = MU9["V"], MU9["T"], MU9["tri"], MU9["H"].astype(float), float(MU9["RAD"])
DEV = "cuda:0"
sim9 = US.UniSim(V9, T9, 0.140, device=DEV, tri=tri9); DT9 = 0.4 * sim9.dt_stable(E0, NU)
mode = sys.argv[1]


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


def jload(path, default):
    return json.load(open(path)) if os.path.exists(path) else default


def setup_take(n, V):
    """Start rules of unified_run.py (copied from stage 1 s1_runs.setup_take)."""
    tk = load_take(f"{PH}/takes/FoamDice_T{n}.npz"); pts = np.load(f"{PH}/takes/FoamDice_T{n}_frames.npz")["pts"].astype(float)
    runs = split_by_force(tk["F"][:, 2]); pnum = list(range(1, len(runs) + 1))
    if runs[0][0] == 0 and (tk["F"][0, 2] - np.median(tk["F"][:, 2]) > 2.0 or tk["tip"][0, 2] < tk["top"][0] + 0.002):
        runs.pop(0); pnum.pop(0)
    f0, f1 = runs[0][0], runs[-1][1]
    R0, p0, rms0, _ = DD.init_pose(pts[f0], H, RAD); poses = [(R0, p0, rms0)]
    for i0, _ in runs[1:]:
        R, p, r_, _ = DD.fit_pose(pts[i0], H, RAD, poses[-1][0], poses[-1][1]); poses.append((R, p, r_))
    X0 = V @ R0.T + p0; lift = -float(X0[:, 2].min()); X0[:, 2] += lift
    ax = tk["axis"] * np.sign(tk["axis"][:, 2:3]); ax = ax / np.linalg.norm(ax, axis=1, keepdims=True)
    anchors = {i0 - f0: poses[p][:2] for p, (i0, _) in enumerate(runs) if p > 0}
    return dict(tk=tk, pts=pts, runs=runs, pnum=pnum, f0=f0, f1=f1, X0=X0, lift=lift, tips=tk["tip"][f0:f1 + 1], axes=ax[f0:f1 + 1], anchors=anchors, poses=poses)


def load_mesh(name):
    if name == "u9":
        return V9, T9, tri9
    M = np.load(f"{S1}/meshes/{name}.npz"); return M["V"], M["T"], M["tri"]


def drop_problem():
    return DropProblem(f"{PH}/takes/FoamDice_drops.npz", f"{PH}/takes/dice_mesh_u9.npz", f"{PH}/takes/drop_poses.npz", f"{PH}/takes/drop_flight.npz")


SETUP = {}


def poke_T1p3(lev, tag, log_name, **kw):
    """T1 poke 3 (window = the poke, run to 6 frames after it); saves out/{tag}.npz and appends to out/{log_name}.json."""
    fn = f"{OUT}/{tag}.npz"
    if os.path.exists(fn):
        return None
    V, T, tri = load_mesh("u9" if lev == "u9" else f"T1p3_{lev}")
    sim = sim9 if lev == "u9" else US.UniSim(V, T, 0.140, device=DEV, tri=tri)
    key = lev
    if key not in SETUP:
        SETUP[key] = setup_take(1, V)
    s = SETUP[key]; i0, i1 = s["runs"][s["pnum"].index(3)]; w0, w1 = i0 - s["f0"], i1 - s["f0"]; n_run = min(len(s["tips"]), w1 + 6)
    if kw.get("cmode", 0) == 0 and "dt" not in kw:
        kw["dt"] = SV.dt_rule(sim, E0, NU, 2e4, DT9)
    E, nu = kw.pop("E", E0), kw.pop("nu", NU); terms = kw.pop("terms", TERMS)
    t0 = time.time()
    r = S2V.run_poke_v2(sim, E, nu, terms, s["X0"], s["tips"], s["axes"], settle=0.2, anchors=s["anchors"], win=(w0, w1), n_run=n_run, **kw)
    sec = time.time() - t0
    np.savez_compressed(fn, F=r["F"], Ffloor=r["Ffloor"], rec=r["rec"], recf=r["recf"], R=r["R"], c=r["c"], Xw=r["Xw"], JF=r["JF"], jrun=r["jrun"], jstep=r["jstep"],
                        win=np.array(r["win"]), f0=s["f0"], i0=i0, i1=i1, sub=r["sub"], dt=r["dt"], tips=s["tips"], axes=s["axes"], dt_frames=r["dt_frames"],
                        kt_frames=r["kt_frames"], sub_w=r["sub_w"], anchors=json.dumps({str(k): v for k, v in r["anchors"].items()}), T=T, tri=tri, V=V, lift=s["lift"],
                        nrun=r["nf"], sub_needed_max=r["sub_needed_max"], sub_cap=r["sub_cap"])
    log = jload(f"{OUT}/{log_name}.json", [])
    entry = dict(case=tag, nodes=len(V), tets=len(T), dt=r["dt"], sub=r["sub"], frames=r["nf"], sec=sec, peak=float(r["F"][w0:w1 + 1, 2].max()),
                 end_pen_max_mm=1e3 * float(r["rec"][:, 15].max()), jmin=float(r["jrun"].min()), sub_needed_max=int(r["sub_needed_max"]), sub_w_max=float(r["sub_w"].max()),
                 settings={k: (v if not isinstance(v, np.ndarray) else None) for k, v in kw.items() if k != "anchors"})
    log.append(entry); jdump(log, f"{OUT}/{log_name}.json"); print(entry, flush=True)
    return entry


def contact_ratio(sim, lev):
    """m_i / A_i (kg/m^2) of the surface nodes in the end-face contact patch of the reference run at its peak (for the first k_A guess)."""
    a = S2V.node_area_all(sim); m = sim.masses(); return a, m


# ------------------------------------------------------------------------------------------------------------------------------------ verify
if mode == "verify":
    s = setup_take(1, V9); n = 12; out = {}
    a = sim9.run_poke(E0, NU, TERMS, s["X0"], s["tips"][:n], s["axes"][:n], settle=0.2, dt=DT9)
    c = S2V.run_poke_v2(sim9, E0, NU, TERMS, s["X0"], s["tips"][:n], s["axes"][:n], settle=0.2, dt=DT9, win=(3, 8))
    out["poke"] = dict(frames=n, identical_F=bool(np.array_equal(a["F"], c["F"])), max_abs_dF_N=float(np.abs(a["F"] - c["F"]).max()), peakF=float(np.abs(a["F"]).max()),
                       max_abs_dX_frame8_m=float(np.abs(a["x"][8].astype(float) - c["Xw"][8 - 3].astype(float)).max()), dt=c["dt"])
    dp = drop_problem(); ds = DS.DropSim(V9, T9, 0.140, device=DEV, tri=tri9); st = dp.start[0]; n = 15
    kw = dict(z_floor=st["zf"], g_eff=dp.g_eff, kdrag=dp.k, dt=DT9, wc=min(2e4, 0.9 / DT9))
    a = ds.run(E0, NU, TERMS, 0.3, st["c"], st["R"], st["v"], st["w"], n, **kw)
    c = S2V.run_drop_v2(ds, E0, NU, TERMS, 0.3, st["c"], st["R"], st["v"], st["w"], n, **kw)
    m = ds.masses(); KE0 = 0.5 * (m * ((st["v"] + np.cross(st["w"], (V9 - ds.com) @ np.asarray(st["R"]).T)) ** 2).sum(1)).sum()
    out["drop"] = dict(frames=n, max_abs_dX_m=float(np.abs(a["x"].astype(np.float32) - c["x"]).max()), identical_X=bool(np.array_equal(a["x"].astype(np.float32), c["x"])),
                       kinetic_split_closure_J=float(abs(np.cumsum(c["rec"][:, [18, 19, 21, 22, 23]].sum(1))[-1] - (c["rec"][-1, 26] - KE0))))
    # the hooked kernels with the production settings against the stage 1 variant (same records)
    c1 = SV.run_drop_var(ds, E0, NU, TERMS, 0.3, st["c"], st["R"], st["v"], st["w"], n, **kw)
    out["drop"]["vs_stage1_variant_identical_X"] = bool(np.array_equal(c1["x"], c["x"])); out["drop"]["vs_stage1_rec_max_abs"] = float(np.abs(c1["rec"] - c["rec"]).max())
    jdump(out, f"{OUT}/verify2.json"); print(json.dumps(out, indent=1))

# ------------------------------------------------------------------------------------------------------------------------------------ 2A.1
elif mode == "cal":
    ref = poke_T1p3("u9", "cal_u9_prod", "runs_cal")
    log = jload(f"{OUT}/runs_cal.json", []); ref = [e for e in log if e["case"] == "cal_u9_prod"][0]
    Z = np.load(f"{OUT}/cal_u9_prod.npz"); w0 = int(Z["win"][0]); kpk = int(np.argmax(Z["F"][w0:int(Z["win"][1]) + 1, 2]))
    # first guess: k_A = wc^2 * (sum m / sum A) over the surface nodes inside the stick radius + 3 mm at the peak frame
    X = Z["Xw"][kpk].astype(float); tp = Z["tips"][w0 + kpk]; ax = Z["axes"][w0 + kpk]; q = X - tp; h = q @ ax; rr = np.linalg.norm(q - np.outer(h, ax), axis=1)
    surf = np.unique(tri9); a_ = S2V.node_area_all(sim9); m_ = sim9.masses()
    sel = surf[(rr[surf] < 0.013) & (h[surf] > -0.004)]
    kA = 4e8 * m_[sel].sum() / a_[sel].sum(); hist = []
    cal = dict(reference=ref, first_guess=dict(kA=kA, nodes=int(len(sel)), m_over_A=float(m_[sel].sum() / a_[sel].sum())), iterations=hist)
    for it in range(5):
        e = poke_T1p3("u9", f"cal_u9_area_{it}", "runs_cal", cmode=1, kA=kA) or [x for x in jload(f"{OUT}/runs_cal.json", []) if x["case"] == f"cal_u9_area_{it}"][0]
        dpk = (e["peak"] - ref["peak"]) / ref["peak"]; dpen = e["end_pen_max_mm"] - ref["end_pen_max_mm"]
        hist.append(dict(it=it, kA=kA, peak=e["peak"], pen_mm=e["end_pen_max_mm"], peak_rel_diff=dpk, pen_diff_mm=dpen, dt=e["dt"], sub=e["sub"]))
        print("cal", hist[-1], flush=True)
        if abs(dpk) <= 0.005 and abs(dpen) <= 0.05:
            break
        kA = kA * (e["end_pen_max_mm"] / ref["end_pen_max_mm"]) ** 1.0                               # penetration ~ 1 / k_A
    cal["kA"] = hist[-1]["kA"]; cal["pass"] = bool(abs(hist[-1]["peak_rel_diff"]) <= 0.005 and abs(hist[-1]["pen_diff_mm"]) <= 0.05)
    cal["case"] = f"cal_u9_area_{hist[-1]['it']}"
    sim_dt = dict(u9=dict(dt_el=0.4 * sim9.dt_stable(E0, NU), dt_contact=S2V.contact_dt(sim9, cal["kA"])[0], omega_max_over_wc=S2V.contact_dt(sim9, cal["kA"])[1] / 2e4))
    for lev in ("r45", "r30"):
        V, T, tri = load_mesh(f"T1p3_{lev}"); sm = US.UniSim(V, T, 0.140, device=DEV, tri=tri)
        sim_dt[lev] = dict(dt_el=0.4 * sm.dt_stable(E0, NU), dt_contact=S2V.contact_dt(sm, cal["kA"])[0], omega_max_over_wc=S2V.contact_dt(sm, cal["kA"])[1] / 2e4)
    cal["dt_rule"] = sim_dt; jdump(cal, f"{OUT}/cal2a1.json"); print(json.dumps(cal, indent=1, default=float))

# ------------------------------------------------------------------------------------------------------------------------------------ 2A.2/2A.3
elif mode == "conv":
    kA = json.load(open(f"{OUT}/cal2a1.json"))["kA"]
    for z in (0.0, 0.2):
        for lev in ("u9", "r45", "r30"):
            poke_T1p3(lev, f"conv_{lev}_z{int(z * 10)}", "runs_conv", cmode=1, kA=kA, zeta=z)

# ------------------------------------------------------------------------------------------------------------------------------------ 2A.4
elif mode == "block":
    kA = json.load(open(f"{OUT}/cal2a1.json"))["kA"]; zch = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
    Hb = np.array([0.06, 0.06, 0.02]); Vb, Tb, trib, infb = DS.make_mesh(Hb, 0.004, 0.009); rho = 0.140 / DS.DropSim(V9, T9, 0.140).vol.sum()
    ds = DS.DropSim(Vb, Tb, rho * DS.DropSim(Vb, Tb, 1.0).vol.sum(), device=DEV, tri=trib); EH = 100.0 * E0
    dtb = min(0.4 * ds.dt_stable(EH, NU), S2V.contact_dt(ds, kA)[0])
    out = dict(block=dict(H_mm=(1e3 * Hb).tolist(), nodes=len(Vb), tets=len(Tb), mass=ds.mass, E=EH, dt=dtb, kA=kA), runs=[])
    for z in sorted({0.0, zch}):
        for mu in (0.0, 0.3, 1.0):
            c0 = np.array([0.0, 0.0, Hb[2] + 0.001]); t0 = time.time()
            r = S2V.run_drop_v2(ds, EH, NU, TERMS, mu, c0, np.eye(3), [0, 0, -5.0], [0, 0, 0], 7, z_floor=0.0, g_eff=9.81, kdrag=0.0, dt=dtb, cmode=1, kA=kA, zeta=z)
            rc = r["rec"]; com = rc[:, 9:12] / r["M"]; on = np.where(rc[:, 12] > 0)[0]; last = int(on[-1]); dt = r["dt"]
            vel = np.gradient(com, dt, axis=0); k = min(last + 40, len(com) - 1)
            out["runs"].append(dict(zeta=z, mu=mu, vz_rebound=float(vel[k, 2] + 9.81 * (k - last) * dt), vh_rebound=float(np.hypot(*vel[k, :2])),
                                    contact_ms=1e3 * (last - on[0] + 1) * dt, Jn=float(rc[:, 0].sum()), Jt=rc[:, 1:3].sum(0).tolist(), fric_work_J=float(rc[:, 19].sum()),
                                    max_node_fric_work=float(rc[:, 20].max()), pen_max_mm=1e3 * float(rc[:, 16].max()), sec=time.time() - t0, dt=dt, sub=r["sub"]))
            print("block", out["runs"][-1], flush=True)
    for z in sorted({0.0, zch}):
        vz = [o["vz_rebound"] for o in out["runs"] if o["zeta"] == z]; out[f"vz_spread_z{int(z * 10)}"] = float(max(vz) - min(vz))
    jdump(out, f"{OUT}/block2a4.json"); print({k: v for k, v in out.items() if k.startswith("vz_spread")})

# ------------------------------------------------------------------------------------------------------------------------------------ 2A.5(b)
elif mode == "d2tilt":
    A = json.load(open(f"{OUT}/data2a5.json"))["b"]; dp = drop_problem(); i = 1; st = dp.start[i]
    nrm = np.array(A["D2"]["floor_normal_used"], float); gdir = -np.array(A["D2"]["g_vec"]) / np.linalg.norm(A["D2"]["g_vec"])
    # frame in which the measured floor is z = const: rotation Q taking nrm to e_z; gravity = g_eff * Q (-gdir)
    from scipy.spatial.transform import Rotation as Rot
    ax_ = np.cross(nrm, [0, 0, 1.0]); s_ = np.linalg.norm(ax_); Q = Rot.from_rotvec(ax_ / s_ * np.arcsin(s_)).as_matrix() if s_ > 1e-12 else np.eye(3)
    piv = np.array([st["c"][0], st["c"][1], st["zf"]])                                                  # rotate about the floor point under the start
    c0 = Q @ (st["c"] - piv) + piv; R0 = Q @ st["R"]; v0 = Q @ st["v"]; w0 = Q @ st["w"]; gvec = dp.g_eff * (Q @ (-gdir))
    nf = dp.n_frames(i, full=True); ds = DS.DropSim(V9, T9, 0.140, device=DEV, tri=tri9); out = dict(Q=Q, gvec=gvec, angle_deg=A["D2"]["angle_floor_gravity_deg"])
    for tag, g_ in (("tilted", gvec), ("level", np.array([0, 0, -dp.g_eff]))):
        cc, RR, vv, ww = (c0, R0, v0, w0) if tag == "tilted" else (st["c"], st["R"], st["v"], st["w"])
        r = S2V.run_drop_v2(ds, E0, NU, TERMS, 0.3, cc, RR, vv, ww, nf, z_floor=st["zf"], g_eff=dp.g_eff, kdrag=dp.k, dt=DT9, wc=2e4, gvec=g_)
        m = ds.masses(); X = r["x"]; Rr = np.zeros((nf, 3, 3)); cs = np.zeros((nf, 3))
        for k in range(nf):
            Rr[k], cs[k] = SV.rigid(X[k].astype(float), m, V9)
        if tag == "tilted":                                                                            # back to the data frame
            cs = (cs - piv) @ Q + piv; Rr = np.einsum("ji,njk->nik", Q, Rr)
        np.savez_compressed(f"{OUT}/d2tilt_{tag}.npz", R=Rr, c=cs, j0=st["j0"], zf=st["zf"])
        out[tag] = dict(frames=nf)
    jdump(out, f"{OUT}/d2tilt.json"); print("d2tilt done")

# ------------------------------------------------------------------------------------------------------------------------------------ 2B
elif mode == "drops":
    ch = json.load(open(f"{OUT}/choice2a.json")); kA = ch["kA"]; zeta = ch["zeta"]; only = sys.argv[2:]
    dp = drop_problem(); A4 = json.load(open(f"{S1}/out/data1a.json"))["1A4"]; log = jload(f"{OUT}/runs2b.json", [])
    CASES = [(lev, kx, mu) for lev in ("u9", "e45") for kx in (1, 2) for mu in (0.3, 0.6)] + [("u9", 1, "el"), ("e45", 2, "el")]
    for dname, i in (("D1", 0), ("D3", 2)):
        st = dict(dp.start[i]); ns = A4[str(i)]["new_start"]
        if ns is not None:
            st["c"], st["v"], st["w"] = np.array(ns["c"]), np.array(ns["v"]), np.array(ns["w"])
        nf = dp.n_frames(i, full=True)
        for lev, kx, mu in CASES:
            cname = f"{dname}_{lev}_k{kx}_m{mu if mu == 'el' else int(round(mu * 10))}"
            if (only and cname not in only) or os.path.exists(f"{OUT}/2b_{cname}.npz"):
                continue
            V, T, tri = load_mesh("u9" if lev == "u9" else f"{dname}_{lev}")
            ds = DS.DropSim(V, T, 0.140, device=DEV, tri=tri); dt = min(0.4 * ds.dt_stable(E0, NU), S2V.contact_dt(ds, kA * kx)[0], DT9)
            terms, mu_f, z_ = (TERMS, mu, zeta) if mu != "el" else ([], 0.0, 0.0)
            t0 = time.time()
            r = S2V.run_drop_v2(ds, E0, NU, terms, mu_f, st["c"], st["R"], st["v"], st["w"], nf, z_floor=st["zf"], g_eff=dp.g_eff, kdrag=dp.k, dt=dt, cmode=1, kA=kA * kx, zeta=z_)
            sec = time.time() - t0; m = ds.masses(); X = r["x"]; Rr = np.zeros((nf, 3, 3)); cc = np.zeros((nf, 3))
            for k in range(nf):
                Rr[k], cc[k] = SV.rigid(X[k].astype(float), m, V)
            rc = r["rec"]; on = np.where(rc[:, 12] > 0)[0]; lo = max(int(on[0]) - 200, 0) if len(on) else 0
            surf = np.unique(tri); kpk = int(np.argmax(rc[:, 0])) // r["sub"] + 1
            np.savez_compressed(f"{OUT}/2b_{cname}.npz", R=Rr, c=cc, rec_lo=lo, rec=rc[lo:], sub=r["sub"], dt=r["dt"], M=r["M"], Xpk=X[kpk], kpk=kpk, Xs=X[:, surf], surf=surf,
                                JFmin=r["JF"].min(1), JF=r["JF"].astype(np.float16), jrun=r["jrun"], jstep=r["jstep"], V=V, T=T, tri=tri, j0=st["j0"], zf=st["zf"],
                                start_c=st["c"], start_v=st["v"], start_w=st["w"], start_R=st["R"], kA=kA * kx, zeta=z_, mu=-1.0 if mu == "el" else mu)
            log.append(dict(case=cname, nodes=len(V), tets=len(T), dt=r["dt"], sub=r["sub"], frames=nf, sec=sec, jmin=float(r["jrun"].min()), max_node_fric_work=float(rc[:, 20].max())))
            jdump(log, f"{OUT}/runs2b.json"); print(log[-1], flush=True)

# ------------------------------------------------------------------------------------------------------------------------------------ 2C.2
elif mode == "foam":
    ch = json.load(open(f"{OUT}/choice2a.json")); kA = ch["kA"]; zeta = ch["zeta"]; lev = ch["level"]; only = sys.argv[2:]
    FAST = [(0.3, 0.003)]; SLOW = (0.3, 0.3)
    CASES = {"nh_g3": dict(mat=0, terms=FAST + [SLOW]), "nh_g0": dict(mat=0, terms=FAST),
             "hf2_g3": dict(mat=1, ha=2.0, terms=FAST + [SLOW]), "hf2_g0": dict(mat=1, ha=2.0, terms=FAST),
             "hf8_g3": dict(mat=1, ha=8.0, terms=FAST + [SLOW]), "hf8_g0": dict(mat=1, ha=8.0, terms=FAST)}
    for nm, c in CASES.items():
        if only and nm not in only:
            continue
        kw = dict(cmode=1, kA=kA, zeta=zeta, terms=c["terms"])
        if c["mat"] == 1:
            kw.update(mat=1, hmu=MU0, ha=c["ha"], E=2.0 * MU0, nu=0.0)
        poke_T1p3(lev, f"foam_{nm}", "runs_foam", **kw)

# ------------------------------------------------------------------------------------------------------------------------------------ 2C.4
elif mode == "foamdrop":
    ch = json.load(open(f"{OUT}/choice2a.json")); ch2 = json.load(open(f"{OUT}/choice2b.json")); nm = sys.argv[2]; ha = 2.0 if nm.startswith("hf2") else 8.0
    terms = [(0.3, 0.003), (0.3, 0.3)] if nm.endswith("g3") else [(0.3, 0.003)]
    dp = drop_problem(); A4 = json.load(open(f"{S1}/out/data1a.json"))["1A4"]; log = jload(f"{OUT}/runs2c4.json", [])
    for dname, i in (("D1", 0), ("D3", 2)):
        cname = f"{dname}_{nm}"; st = dict(dp.start[i]); nf = dp.n_frames(i, full=True)
        if os.path.exists(f"{OUT}/2c4_{cname}.npz"):
            continue
        lev = ch2["level"]; kA = ch["kA"] * ch2["kx"]; mu = ch2["mu"]
        V, T, tri = load_mesh("u9" if lev == "u9" else f"{dname}_{lev}"); ds = DS.DropSim(V, T, 0.140, device=DEV, tri=tri)
        dt = min(0.4 * ds.dt_stable(E0, NU), S2V.contact_dt(ds, kA)[0], DT9); t0 = time.time()
        r = S2V.run_drop_v2(ds, 2 * MU0, 0.0, terms, mu, st["c"], st["R"], st["v"], st["w"], nf, z_floor=st["zf"], g_eff=dp.g_eff, kdrag=dp.k, dt=dt, cmode=1, kA=kA,
                            zeta=ch["zeta"], mat=1, hmu=MU0, ha=ha, sub_cap=8)
        sec = time.time() - t0; m = ds.masses(); X = r["x"]; Rr = np.zeros((nf, 3, 3)); cc = np.zeros((nf, 3))
        for k in range(nf):
            Rr[k], cc[k] = SV.rigid(X[k].astype(float), m, V)
        rc = r["rec"]; on = np.where(rc[:, 12] > 0)[0]; lo = max(int(on[0]) - 200, 0) if len(on) else 0; kpk = 1 + int(np.argmax(rc[:, 0])) // r["sub"]
        np.savez_compressed(f"{OUT}/2c4_{cname}.npz", R=Rr, c=cc, rec_lo=lo, rec=rc[lo:], dts=r["dts"][lo:], sub=r["sub"], dt=r["dt"], M=r["M"], Xpk=X[min(kpk, nf - 1)], kpk=kpk,
                            JF=r["JF"].astype(np.float16), jrun=r["jrun"], V=V, T=T, tri=tri, j0=st["j0"], zf=st["zf"], start_R=st["R"], kA=kA, mu=mu)
        log.append(dict(case=cname, sec=sec, dt=r["dt"], sub=r["sub"], sub_needed_max=int(r["sub_needed_max"]), jmin=float(r["jrun"].min()))); jdump(log, f"{OUT}/runs2c4.json"); print(log[-1], flush=True)
print("done", mode)
