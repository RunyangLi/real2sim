"""Stage 1 simulation runs (variant module s1_var, production code untouched).
    python s1_runs.py verify                  GPU identity: production kernels vs s1_var with the production switches (poke T1, drop D1)
    python s1_runs.py mesh                    locally refined meshes: T1 poke 3 and T3 poke 5 (4.5, 3 mm), D1 and D3 first touch-down edge (4.5 mm)
    python s1_runs.py fric                    1C.0 friction unit tests
    python s1_runs.py 1b                      1B: 7 cases x 2 pokes
    python s1_runs.py 1c                      1C: 2 x 2 x 2 cases x (D1, D3), plus elastic frictionless twins for the numerical energy error
"""
import os, sys, json, time, numpy as np
PH = os.path.expanduser("~/r2s_pokeflex/phys"); S0 = os.path.expanduser("~/r2s_pokeflex/stage0"); S1 = os.path.expanduser("~/r2s_pokeflex/stage1")
OUT = S1 + "/out"; MESH = S1 + "/meshes"; os.makedirs(OUT, exist_ok=True); os.makedirs(MESH, exist_ok=True)
sys.path.insert(0, PH); sys.path.insert(0, S1)
import drop_sim as DS, unified_sim as US, drop_data as DD, s1_var as SV, s1_mesh as SM
from drop_eval import DropProblem
from poke_real import load_take
from poke_obj import split_by_force

E0, NU, TERMS = 63600.26, 0.1, [(0.3, 0.003), (0.3, 0.3)]
MU0 = np.load(f"{PH}/takes/dice_mesh_u9.npz"); V9, T9, tri9, H, RAD = MU0["V"], MU0["T"], MU0["tri"], MU0["H"].astype(float), float(MU0["RAD"])
DEV = "cuda:0"
sim9 = US.UniSim(V9, T9, 0.140, device=DEV, tri=tri9); DT9 = 0.4 * sim9.dt_stable(E0, NU)
TARGETS = {"T1p3": (1, 3), "T3p5": (3, 5)}
DROPS = {"D1": 0, "D3": 2}
mode = sys.argv[1]


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


def setup_take(n, V):
    """Start rules of unified_run.py for the mesh V (truncated first poke skipped, init_pose seed 0, lift to the table, axis sign, anchors)."""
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
    M = np.load(f"{MESH}/{name}.npz"); return M["V"], M["T"], M["tri"]


def drop_problem():
    return DropProblem(f"{PH}/takes/FoamDice_drops.npz", f"{PH}/takes/dice_mesh_u9.npz", f"{PH}/takes/drop_poses.npz", f"{PH}/takes/drop_flight.npz")


# ------------------------------------------------------------------------------------------------------------------------------------ verify
if mode == "verify":
    s = setup_take(1, V9); n = 12; out = {}
    a = sim9.run_poke(E0, NU, TERMS, s["X0"], s["tips"][:n], s["axes"][:n], settle=0.2, dt=DT9)
    b = sim9.run_poke(E0, NU, TERMS, s["X0"], s["tips"][:n], s["axes"][:n], settle=0.2, dt=DT9)
    c = SV.run_poke_var(sim9, E0, NU, TERMS, s["X0"], s["tips"][:n], s["axes"][:n], settle=0.2, dt=DT9, win=(3, 8))
    out["poke"] = dict(frames=n, prod_vs_prod_F=float(np.abs(a["F"] - b["F"]).max()), prod_vs_var_F=float(np.abs(a["F"] - c["F"]).max()),
                                                     prod_vs_prod_X=float(np.abs(a["x"] - b["x"]).max()),
                                                     identical_F=bool(np.array_equal(a["F"], c["F"])), peakF=float(np.abs(a["F"]).max()),
                                                     rec_sum_vs_F=float(max(np.abs(c["rec"][(k - 3) * c["sub"]:(k - 2) * c["sub"], 0:12].reshape(-1, 4, 3).sum(1).mean(0) - c["F"][k]).max() for k in range(3, 9))))
    # last-frame node positions: production keeps all nodes in x; the variant keeps the window frames
    out["poke"]["prod_vs_var_X_frame8"] = float(np.abs(a["x"][8].astype(float) - c["Xw"][8 - 3].astype(float)).max())
    dp = drop_problem(); ds = DS.DropSim(V9, T9, 0.140, device=DEV, tri=tri9); st = dp.start[0]; n = 15
    kw = dict(z_floor=st["zf"], g_eff=dp.g_eff, kdrag=dp.k, dt=DT9, wc=min(2e4, 0.9 / DT9))
    a = ds.run(E0, NU, TERMS, 0.3, st["c"], st["R"], st["v"], st["w"], n, **kw); b = ds.run(E0, NU, TERMS, 0.3, st["c"], st["R"], st["v"], st["w"], n, **kw)
    c = SV.run_drop_var(ds, E0, NU, TERMS, 0.3, st["c"], st["R"], st["v"], st["w"], n, **kw)
    out["drop"] = dict(frames=n, prod_vs_prod_X=float(np.abs(a["x"] - b["x"]).max()), prod_vs_var_X=float(np.abs(a["x"].astype(np.float32) - c["x"]).max()),
                       kinetic_split_closure_J=float(np.abs(np.cumsum(c["rec"][:, [18, 19, 21, 22, 23]].sum(1))[-1] - (c["rec"][-1, 26] - 0.5 * (ds.masses() * ((st["v"] + np.cross(st["w"], (V9 - ds.com) @ np.asarray(st["R"]).T)) ** 2).sum(1)).sum()))))
    jdump(out, f"{OUT}/verify1.json"); print(json.dumps(out, indent=1))

# ------------------------------------------------------------------------------------------------------------------------------------ meshes
elif mode == "mesh":
    info = {}
    for name, (n, pk) in TARGETS.items():
        Z = np.load(f"{S0}/out/poke_T{n}_s1.npz"); X = Z["X"]; f0 = int(Z["f0"]); runs = Z["runs"]; pn = list(Z["pnum"]); tips = Z["tips"]
        tk = load_take(f"{PH}/takes/FoamDice_T{n}.npz"); ax = tk["axis"] * np.sign(tk["axis"][:, 2:3]); ax = ax / np.linalg.norm(ax, axis=1, keepdims=True)
        i0, i1 = map(int, runs[pn.index(pk)]); Fz = Z["F"][:, 2]; m9 = sim9.masses()
        seg_fr = [i for i in range(i0, i1 + 1) if Fz[i - f0] > 2.0]; kd = i0 + int(np.argmin(tips[i0 - f0:i1 - f0 + 1, 2]))
        seg_fr = [i for i in seg_fr if i <= kd] or [kd]
        segs = []
        for i in seg_fr:                                                                                 # deepest tip point in body coordinates, pose of frame i
            R, c = SV.rigid(X[i - f0].astype(float), m9, V9)
            qb = R.T @ (tips[kd - f0] - c) + sim9.com; ab = R.T @ ax[kd]
            segs.append((qb - 0.015 * ab, qb + 0.30 * ab))
        info[name] = dict(frames=[i0, i1, kd], seg_frames=seg_fr, seg_bottom_mm=[(1e3 * a_).round(1).tolist() for a_, _ in segs])
        for sf in (0.0045, 0.003):
            fld = SM.SizeField(segs, 0.030, sf, 0.009, 0.025); t0 = time.time()
            Vm, Tm, trim, inf = SM.variable_mesh(H, RAD, fld); inf["sec"] = time.time() - t0
            nm = f"{name}_r{int(round(sf * 1e4))}"; np.savez_compressed(f"{MESH}/{nm}.npz", V=Vm, T=Tm, tri=trim, H=H, RAD=RAD); info[name][nm] = inf
            print(nm, inf, flush=True)
    dp = drop_problem()
    for name, i in DROPS.items():
        st = dp.start[i]; R = st["R"]; d = R.T @ np.array([0, 0, -1.0]); q = np.sign(d) * (H - RAD) + RAD * d / np.linalg.norm(d)
        k = int(np.argmin(np.abs(d))); e = np.zeros(3); e[k] = 1.0
        segs = [(q - (H[k] + 0.01) * e, q + (H[k] + 0.01) * e)]
        fld = SM.SizeField(segs, 0.030, 0.0045, 0.009, 0.025); t0 = time.time()
        Vm, Tm, trim, inf = SM.variable_mesh(H, RAD, fld); inf["sec"] = time.time() - t0
        nm = f"{name}_e45"; np.savez_compressed(f"{MESH}/{nm}.npz", V=Vm, T=Tm, tri=trim, H=H, RAD=RAD, q=q, edge_axis=k)
        info[name] = dict(lowest_dir_body=d.tolist(), support_point_mm=(1e3 * q).tolist(), edge_axis=k, **{nm: inf}); print(nm, info[name], flush=True)
    jdump(info, f"{OUT}/meshes.json")

# ------------------------------------------------------------------------------------------------------------------------------------ 1C.0
elif mode == "fric":
    ds = DS.DropSim(V9, T9, 0.140, device=DEV, tri=tri9); m = ds.masses(); out = dict(normal=[], incline=[])
    # (a) pure normal impact, flat face down, no horizontal velocity, no spin
    for mu in (0.0, 0.3, 1.0):
        c0 = np.array([0.0, 0.0, H[2] + 0.001]); r = SV.run_drop_var(ds, E0, NU, TERMS, mu, c0, np.eye(3), [0, 0, -5.0], [0, 0, 0], 13, z_floor=0.0, g_eff=9.81, kdrag=0.0, dt=DT9, wc=2e4)
        rc = r["rec"]; com = rc[:, 9:12] / r["M"]; on = np.where(rc[:, 12] > 0)[0]; last = int(on[-1]); dt = r["dt"]
        vel = np.gradient(com, dt, axis=0); k = min(last + 40, len(com) - 1)
        vz_sep = float(vel[k, 2] + 9.81 * (k - last) * dt)
        out["normal"].append(dict(mu=mu, vz_rebound=vz_sep, vh_rebound=float(np.hypot(*vel[k, :2])), contact_ms=1e3 * (last - on[0] + 1) * dt,
                                  Jn=float(rc[:, 0].sum()), fric_work_J=float(rc[:, 19].sum()), max_node_fric_work=float(rc[:, 20].max()), Jt=rc[:, 1:3].sum(0).tolist()))
        print("normal", out["normal"][-1], flush=True)
    # (b) block on an incline: gravity tilted by theta about the y axis (floor stays z = 0), body at rest on its face
    for mu, thetas in ((0.3, (12, 15, 18, 22, 26, 30)), (0.6, (27, 33, 38))):
        for th in thetas:
            tr = np.radians(th); gvec = 9.81 * np.array([np.sin(tr), 0.0, -np.cos(tr)])
            c0 = np.array([0.0, 0.0, H[2] + 0.0002]); nfr = 37
            r = SV.run_drop_var(ds, E0, NU, TERMS, mu, c0, np.eye(3), [0, 0, 0], [0, 0, 0], nfr, z_floor=0.0, g_eff=9.81, kdrag=0.0, dt=DT9, wc=2e4, gvec=gvec)
            rc = r["rec"]; com = rc[:, 9:12] / r["M"]; dt = r["dt"]; tt = np.arange(len(com)) * dt
            sel = tt > 0.25; cpar = np.polyfit(tt[sel], com[sel, 0], 2); a = 2.0 * cpar[0]; vend = float(np.polyval(np.polyder(cpar), tt[-1]))
            a_th = 9.81 * (np.sin(tr) - mu * np.cos(tr)); slide = a_th > 0
            mu_eff = (np.sin(tr) - a / 9.81) / np.cos(tr)
            out["incline"].append(dict(mu=mu, theta=th, a_sim=float(a), a_theory=float(max(a_th, 0.0)), slides_theory=bool(slide), disp_x_mm=1e3 * float(com[-1, 0] - com[0, 0]),
                                       v_end=vend, mu_eff=float(mu_eff), theta_c_eff=float(np.degrees(np.arctan(mu_eff))), theta_c=float(np.degrees(np.arctan(mu))),
                                       fric_work_J=float(rc[:, 19].sum()), max_node_fric_work=float(rc[:, 20].max()), tilt_note="tipping limit 45 deg"))
            print("incline", out["incline"][-1], flush=True)
    vz = [o["vz_rebound"] for o in out["normal"]]
    sl = [o for o in out["incline"] if o["slides_theory"]]
    out["checks"] = dict(vz_spread=float(max(vz) - min(vz)), max_rel_err_a=float(max(abs(o["a_sim"] - o["a_theory"]) / o["a_theory"] for o in sl)),
                         max_rel_err_theta_c=float(max(abs(o["theta_c_eff"] - o["theta_c"]) / o["theta_c"] for o in sl)),
                         max_node_fric_work=float(max([o["max_node_fric_work"] for o in out["normal"] + out["incline"]])),
                         stick_cases_max_disp_mm=float(max([abs(o["disp_x_mm"]) for o in out["incline"] if not o["slides_theory"]] or [0.0])))
    jdump(out, f"{OUT}/fric.json"); print(json.dumps(out["checks"], indent=1))

# ------------------------------------------------------------------------------------------------------------------------------------ 1C.0 diagnosis
elif mode == "fric2":
    # flat block (half sizes 60 x 60 x 20 mm, edge radius 4 mm): no tipping below 70 deg, small rounded edges; same material and contact code
    Hb = np.array([0.06, 0.06, 0.02]); Vb, Tb, trib, infb = DS.make_mesh(Hb, 0.004, 0.009); rho = 0.140 / DS.DropSim(V9, T9, 0.140).vol.sum()
    ds = DS.DropSim(Vb, Tb, rho * DS.DropSim(Vb, Tb, 1.0).vol.sum(), device=DEV, tri=trib); dtb = 0.4 * ds.dt_stable(E0, NU)
    out = dict(block=dict(H_mm=(1e3 * Hb).tolist(), r_mm=4.0, nodes=len(Vb), tets=len(Tb), mass=ds.mass, dt=dtb), normal=[], incline=[])
    for mu in (0.0, 0.3, 1.0):
        c0 = np.array([0.0, 0.0, Hb[2] + 0.001]); r = SV.run_drop_var(ds, E0, NU, TERMS, mu, c0, np.eye(3), [0, 0, -5.0], [0, 0, 0], 13, z_floor=0.0, g_eff=9.81, kdrag=0.0, dt=dtb, wc=2e4)
        rc = r["rec"]; com = rc[:, 9:12] / r["M"]; on = np.where(rc[:, 12] > 0)[0]; last = int(on[-1]); dt = r["dt"]
        vel = np.gradient(com, dt, axis=0); k = min(last + 40, len(com) - 1)
        out["normal"].append(dict(mu=mu, vz_rebound=float(vel[k, 2] + 9.81 * (k - last) * dt), contact_ms=1e3 * (last - on[0] + 1) * dt, fric_work_J=float(rc[:, 19].sum()),
                                  KE_in_J=0.5 * ds.mass * 25.0, max_node_fric_work=float(rc[:, 20].max())))
        print("block normal", out["normal"][-1], flush=True)
    for mu, thetas in ((0.3, (12, 15, 18, 22, 26, 30)), (0.6, (25, 29, 33, 38, 45))):
        for th in thetas:
            tr = np.radians(th); gvec = 9.81 * np.array([np.sin(tr), 0.0, -np.cos(tr)])
            c0 = np.array([0.0, 0.0, Hb[2] + 0.0002]); nfr = 37
            r = SV.run_drop_var(ds, E0, NU, TERMS, mu, c0, np.eye(3), [0, 0, 0], [0, 0, 0], nfr, z_floor=0.0, g_eff=9.81, kdrag=0.0, dt=dtb, wc=2e4, gvec=gvec)
            rc = r["rec"]; com = rc[:, 9:12] / r["M"]; dt = r["dt"]; tt = np.arange(len(com)) * dt
            sel = tt > 0.25; cpar = np.polyfit(tt[sel], com[sel, 0], 2); a = 2.0 * cpar[0]
            a_th = 9.81 * (np.sin(tr) - mu * np.cos(tr)); mu_eff = (np.sin(tr) - a / 9.81) / np.cos(tr)
            Rl, _ = SV.rigid(r["x"][-1].astype(float), ds.masses(), Vb); tilt = float(np.degrees(np.arccos(np.clip(Rl[2, 2], -1, 1))))
            out["incline"].append(dict(mu=mu, theta=th, a_sim=float(a), a_theory=float(max(a_th, 0.0)), slides_theory=bool(a_th > 0), disp_x_mm=1e3 * float(com[-1, 0] - com[0, 0]),
                                       mu_eff=float(mu_eff), theta_c_eff=float(np.degrees(np.arctan(mu_eff))), theta_c=float(np.degrees(np.arctan(mu))), tilt_end_deg=tilt,
                                       max_node_fric_work=float(rc[:, 20].max())))
            print("block incline", out["incline"][-1], flush=True)
    # the dice of the 1C.0 incline tests: tilt at the end, to check for tipping (rounded box, flat face half width 41 mm, centre 79 mm high)
    dsd = DS.DropSim(V9, T9, 0.140, device=DEV, tri=tri9)
    for mu, th in ((0.6, 27), (0.6, 33), (0.3, 30)):
        tr = np.radians(th); gvec = 9.81 * np.array([np.sin(tr), 0.0, -np.cos(tr)])
        r = SV.run_drop_var(dsd, E0, NU, TERMS, mu, np.array([0.0, 0.0, H[2] + 0.0002]), np.eye(3), [0, 0, 0], [0, 0, 0], 37, z_floor=0.0, g_eff=9.81, kdrag=0.0, dt=DT9, wc=2e4, gvec=gvec)
        Rl, _ = SV.rigid(r["x"][-1].astype(float), dsd.masses(), V9)
        out.setdefault("dice_tilt", []).append(dict(mu=mu, theta=th, tilt_end_deg=float(np.degrees(np.arccos(np.clip(Rl[2, 2], -1, 1))))))
        print("dice tilt", out["dice_tilt"][-1], flush=True)
    vz = [o["vz_rebound"] for o in out["normal"]]; sl = [o for o in out["incline"] if o["slides_theory"]]
    out["checks"] = dict(vz_spread=float(max(vz) - min(vz)), max_rel_err_a=float(max(abs(o["a_sim"] - o["a_theory"]) / o["a_theory"] for o in sl)),
                         max_rel_err_theta_c=float(max(abs(o["theta_c_eff"] - o["theta_c"]) / o["theta_c"] for o in sl)),
                         stick_cases_max_disp_mm=float(max([abs(o["disp_x_mm"]) for o in out["incline"] if not o["slides_theory"]] or [0.0])),
                         max_node_fric_work=float(max([o["max_node_fric_work"] for o in out["normal"] + out["incline"]])))
    jdump(out, f"{OUT}/fric2.json"); print(json.dumps(out["checks"], indent=1))

# ------------------------------------------------------------------------------------------------------------------------------------ 1B
elif mode == "1b":
    CASES = [("u9", 0.0, 2e4), ("r45", 0.0, 2e4), ("r30", 0.0, 2e4), ("u9", 0.002, 2e4), ("r45", 0.002, 2e4), ("r30", 0.002, 2e4), ("r30", 0.0, 4e4)]
    only = sys.argv[2:]                                                                                  # optional: target names
    log = json.load(open(f"{OUT}/runs1b.json")) if os.path.exists(f"{OUT}/runs1b.json") else []
    for tname, (n, pk) in TARGETS.items():
        if only and tname not in only:
            continue
        for lev, rf, wc in CASES:
            cname = f"{tname}_{lev}_f{int(rf * 1e3)}_w{int(wc / 1e4)}"
            if os.path.exists(f"{OUT}/1b_{cname}.npz"):
                continue
            V, T, tri = load_mesh("u9" if lev == "u9" else f"{tname}_{lev}")
            sim = sim9 if lev == "u9" else US.UniSim(V, T, 0.140, device=DEV, tri=tri)
            s = setup_take(n, V); i0, i1 = s["runs"][s["pnum"].index(pk)]; w0, w1 = i0 - s["f0"], i1 - s["f0"]
            dt = SV.dt_rule(sim, E0, NU, wc, DT9); n_run = min(len(s["tips"]), w1 + (6 if tname == "T1p3" else 40))
            t0 = time.time()
            r = SV.run_poke_var(sim, E0, NU, TERMS, s["X0"], s["tips"], s["axes"], dt=dt, wc=wc, settle=0.2, anchors=s["anchors"], rf=rf, win=(w0, w1), n_run=n_run)
            sec = time.time() - t0
            np.savez_compressed(f"{OUT}/1b_{cname}.npz", F=r["F"], Ffloor=r["Ffloor"], rec=r["rec"].astype(np.float32), recf=r["recf"], R=r["R"], c=r["c"], Xw=r["Xw"], JF=r["JF"],
                                jrun=r["jrun"], jstep=r["jstep"], win=np.array(r["win"]), f0=s["f0"], i0=i0, i1=i1, sub=r["sub"], dt=r["dt"], tips=s["tips"], axes=s["axes"],
                                anchors=json.dumps({str(k): v for k, v in r["anchors"].items()}), T=T, tri=tri, V=V, lift=s["lift"], nrun=r["nf"])
            log.append(dict(case=cname, nodes=len(V), tets=len(T), dt=r["dt"], sub=r["sub"], frames=r["nf"], sec=sec, peak=float(r["F"][w0:w1 + 1, 2].max()),
                            jmin=float(r["jrun"].min())))
            jdump(log, f"{OUT}/runs1b.json"); print(log[-1], flush=True)

# ------------------------------------------------------------------------------------------------------------------------------------ 1C
elif mode == "1c":
    dp = drop_problem(); A4 = json.load(open(f"{OUT}/data1a.json"))["1A4"]
    log = json.load(open(f"{OUT}/runs1c.json")) if os.path.exists(f"{OUT}/runs1c.json") else []
    CASES = [(lev, wc, mu) for lev in ("u9", "e45") for wc in (2e4, 4e4) for mu in (0.3, 0.6)] + [("u9", 2e4, "el"), ("e45", 4e4, "el")]
    for dname, i in DROPS.items():
        st = dict(dp.start[i]); ns = A4[str(i)]["new_start"]
        if ns is not None:
            st["c"], st["v"], st["w"] = np.array(ns["c"]), np.array(ns["v"]), np.array(ns["w"])
        nf = dp.n_frames(i, full=True)
        for lev, wc, mu in CASES:
            cname = f"{dname}_{lev}_w{int(wc / 1e4)}_m{mu if mu == 'el' else int(round(mu * 10))}"
            if os.path.exists(f"{OUT}/1c_{cname}.npz"):
                continue
            V, T, tri = load_mesh("u9" if lev == "u9" else f"{dname}_{lev}")
            ds = DS.DropSim(V, T, 0.140, device=DEV, tri=tri); dt = SV.dt_rule(ds, E0, NU, wc, DT9)
            terms, mu_f = (TERMS, mu) if mu != "el" else ([], 0.0)
            t0 = time.time()
            r = SV.run_drop_var(ds, E0, NU, terms, mu_f, st["c"], st["R"], st["v"], st["w"], nf, z_floor=st["zf"], g_eff=dp.g_eff, kdrag=dp.k, dt=dt, wc=wc)
            sec = time.time() - t0; m = ds.masses(); X = r["x"]
            Rr = np.zeros((nf, 3, 3)); cc = np.zeros((nf, 3))
            for k in range(nf):
                Rr[k], cc[k] = SV.rigid(X[k].astype(float), m, V)
            rc = r["rec"]; on = np.where(rc[:, 12] > 0)[0]
            lo = max(int(on[0]) - 200, 0) if len(on) else 0
            surf = np.unique(tri); kpk = int(np.argmax(rc[:, 0])) // r["sub"] + 1
            np.savez_compressed(f"{OUT}/1c_{cname}.npz", R=Rr, c=cc, rec_lo=lo, rec=rc[lo:], sub=r["sub"], dt=r["dt"], M=r["M"], Xpk=X[kpk], kpk=kpk,
                                Xs=X[:, surf], surf=surf, JFmin=r["JF"].min(1), JF=r["JF"].astype(np.float16), jrun=r["jrun"], jstep=r["jstep"], V=V, T=T, tri=tri,
                                j0=st["j0"], zf=st["zf"], start_c=st["c"], start_v=st["v"], start_w=st["w"], start_R=st["R"], wc=wc, mu=-1.0 if mu == "el" else mu)
            log.append(dict(case=cname, nodes=len(V), tets=len(T), dt=r["dt"], sub=r["sub"], frames=nf, sec=sec, jmin=float(r["jrun"].min()),
                            max_node_fric_work=float(rc[:, 20].max())))
            jdump(log, f"{OUT}/runs1c.json"); print(log[-1], flush=True)
print("done", mode)
