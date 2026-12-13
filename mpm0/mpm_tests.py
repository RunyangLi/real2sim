"""mpm0 acceptance tests M0.2-M0.4 and the speed benchmark (solver: mpm_core.py). Products: ~/r2s_pokeflex/mpm0/out/t_*.json, timing in out/timing.log.
    python mpm_tests.py uni   H_MM CM [LAT] [BX BY BZ] [V]   M0.2 uniaxial compression to lambda 0.3 of a block between table and plate (contact CM: 1 A, 2 B)
    python mpm_tests.py cyc   H_MM CM [LAT]                  M0.2 load to lambda 0.5 and unload, Prony off: loop dissipation against (1 - H) s / (s + 1)
    python mpm_tests.py shear H_MM                           M0.2 simple shear to gamma 1 (prescribed affine grid velocity), stress against float64 numpy
    python mpm_tests.py flight H_MM                          M0.3 free flight of the dice (1 m/s, 10 rad/s, no gravity, 0.3 s)
    python mpm_tests.py vib   H_MM                           M0.3 release from 10 % uniform compression, 0.2 s
    python mpm_tests.py edrop H_MM CM                        M0.3 elastic frictionless drop from the D1 start state
    python mpm_tests.py onset H_MM CM [DELTA/H]              M0.4 stick (0.2 m/s) onto a flat block: tip position where the force starts
    python mpm_tests.py rest  H_MM CM [DELTA/H]              M0.4 dice let down onto the table: gap of its bottom surface
    python mpm_tests.py incline H_MM CM                      M0.4 block on a tilted-gravity table, mu 0.3 and 0.6
    python mpm_tests.py hard  H_MM CM                        M0.4 stiff block (modulus x 100), flat impact at 1 m/s, mu 0, 0.3, 1
    python mpm_tests.py speed H_MM [N_INST]                  particle steps per second on the dice
No take is read here (T6 and T7 in particular). Geometry g5 and the D1 start state are read from stage 5 products / phys (read only).
"""
import os, sys, json, time, math, numpy as np
import mpm_core as M

HOME = os.path.expanduser("~/r2s_pokeflex"); OUT = HOME + "/mpm0/out"; os.makedirs(OUT, exist_ok=True)
MAT = dict(sp=6380.0, ep=0.04, eta=1.0, dd=1.0, rt=1.0, hh=0.6, hs=4.0, g1=0.40, g2=0.0)             # stage 4 best (stage 5 gave no new one)
EL = dict(MAT, hh=1.0, g1=0.0)                                                                         # the same law, Prony and hysteresis off
E0 = MAT["sp"] * (1.0 / MAT["ep"] + MAT["eta"])
try:
    _G = json.load(open(HOME + "/stage5/out/geo5.json")); G5 = dict(H=0.5e-3 * np.asarray(_G["L_mm"], float), r=1e-3 * float(_G["r_mm"]), p=float(_G["p"]))
except Exception:
    G5 = dict(H=np.array([0.07803691, 0.07743659, 0.07879155]), r=0.07738658743836213, p=5.620596198396766)
VREF = [None]
D1 = dict(c=[0.3678, 0.0803, 0.1543], v=[0.0794, 0.0189, -3.0654], R=[[-0.274, 0.9197, -0.2812], [-0.8371, -0.372, -0.4011], [-0.4735, 0.1254, 0.8718]],
          w=[0.4375, 0.0978, -0.0924], zf=0.0007, g_eff=9.4614)


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


def tlog(line):
    open(f"{OUT}/timing.log", "a").write(line + "\n"); print(line, flush=True)


def rho_ref():
    if VREF[0] is None:
        VREF[0] = M.shape_volume(G5["H"], G5["r"], G5["p"], 300)
    return 0.140 / VREF[0]


def d1_state():
    """D1 start state from the drop problem (cloud); the printed 4-digit values as a fallback for local smoke tests."""
    try:
        sys.path[:0] = [HOME + "/phys"]
        from drop_eval import DropProblem
        PH = HOME + "/phys"; dp = DropProblem(f"{PH}/takes/FoamDice_drops.npz", f"{PH}/takes/dice_mesh_u9.npz", f"{PH}/takes/drop_poses.npz", f"{PH}/takes/drop_flight.npz")
        st = dp.start[0]; return dict(c=np.asarray(st["c"], float), v=np.asarray(st["v"], float), R=np.asarray(st["R"], float), w=np.asarray(st["w"], float),
                                      zf=float(st["zf"]), g_eff=float(dp.g_eff), k=float(dp.k), j0=int(st["j0"]), nf=len(dp.drops[0]["pts"]) - int(st["j0"]))
    except Exception as e:
        print("D1 fallback", repr(e)[:80]); U, _, Vt = np.linalg.svd(np.asarray(D1["R"])); return dict(D1, R=U @ Vt, k=0.1228, j0=10, nf=49)


def skew(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def block(dims, h, ppc=2):
    Hb = 0.5 * np.asarray(dims, float); S = M.sample_shape(Hb, 0.0, 2.0, h / ppc); return S, Hb


def dice(h, ppc=2):
    return M.sample_shape(G5["H"], G5["r"], G5["p"], h / ppc)


def faces(P):
    """Index sets of the top and bottom outer-band particles of a block (normal within 45 deg of +-z)."""
    sd = P["sd"][:P["n1"]]; n = np.linalg.norm(sd, axis=1); band = P["surf"]
    return np.where(band & (sd[:, 2] > 0.7 * n))[0], np.where(band & (sd[:, 2] < -0.7 * n))[0]


# ============================================================================================================================ M0.2 uniaxial, cyclic
def run_uni(h, cm, lat=0, dims=(0.12, 0.12, 0.03), v=0.05, lam_end=0.3, cyc=False, dl=0.005):
    S, Hb = block(dims, h); P = M.make_parts(S, np.eye(3), [0.0, 0.0, Hb[2]]); L0 = dims[2]; A0 = dims[0] * dims[1]; top, bot = faces(P)
    mat = dict(EL, hh=MAT["hh"]) if cyc else EL
    sim = M.MPM(h, P, [mat], [dict(mu_f=0.0, mu_end=0.0, mu_side=0.0, cmf=cm, cms=cm, g=(0.0, 0.0, 0.0))], mass=rho_ref() * S["V"].sum(), rad=1.0, length=2.0,
                ext=[dims[0] + 0.03, dims[1] + 0.03, L0 + 0.006], mass_scaling=False, vmax=max(2 * v, 0.2))
    sim.lat1d = int(lat); nload = int(round((1 - lam_end) / dl)); path = [1.0 - dl * (k + 1) for k in range(nload)]
    if cyc:
        path += [lam_end + dl * (k + 1) for k in range(nload + 2)]
    rows = []; z_prev = L0; t0 = time.time(); Tfr = dl * L0 / v; lb_prev = 1.0
    for k, lp in enumerate(path):
        z1 = lp * L0; sim.advance(Tfr, (0, 0, z_prev), (0, 0, z1)); f = sim.take_forces()[0]; st = sim.state()[0]; xs = sim.surface_points(); Fm = sim.F.numpy()
        X = sim.x.numpy(); lb = float(xs[top, 2].mean() - xs[bot, 2].mean()) / L0
        rows.append(dict(k=k, lam_plate=lp, lam_plate_mid=0.5 * (lp + z_prev / L0), lam_block=lb, lam_block_mid=0.5 * (lb + lb_prev), F_plate=float(f[0, 2] + f[1, 2]), F_floor=float(f[2, 2]),
                         dz=float(z1 - z_prev), Fzz=float(Fm[:, 2, 2].mean()), Fzz_sd=float(Fm[:, 2, 2].std()), Fxx=float(Fm[:, 0, 0].mean()), Fyy=float(Fm[:, 1, 1].mean()),
                         shear=float(np.abs(Fm[:, [0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1]]).mean()), wx=float((X[:, 0].max() - X[:, 0].min()) / (dims[0] - h / 2)),
                         wy=float((X[:, 1].max() - X[:, 1].min()) / (dims[1] - h / 2)), ke=st["ke"], e_el=st["e_el"], w_int=st["w_int"], w_red=st["w_red"], jmin=st["jmin"],
                         gap_top=float(z1 - xs[top, 2].mean()), gap_bot=float(xs[bot, 2].mean())))
        z_prev = z1; lb_prev = lb
    sec = time.time() - t0; R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    pc = lambda lam: -M.law1_np(np.minimum(lam, 1.0), EL["sp"], EL["ep"], EL["eta"], EL["dd"], E0)[0] * A0
    res = dict(test="cyc" if cyc else "uni", h=h, cm=cm, lat=lat, dims=dims, v=v, n=len(P["x"]), dt=sim.dt0, sec=sec, steps=sim.nstep, rows=rows)
    if not cyc:
        pts = []
        for lam in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
            i = int(np.argmin(np.abs(R["lam_plate_mid"] - lam))); Fs = 0.5 * (R["F_plate"][i] + R["F_floor"][i])
            pts.append(dict(lam=lam, lam_plate_mid=R["lam_plate_mid"][i], lam_block_mid=R["lam_block_mid"][i], F_plate=R["F_plate"][i], F_floor=R["F_floor"][i],
                            F_ana_block=float(pc(R["lam_block_mid"][i])), F_ana_plate=float(pc(R["lam_plate_mid"][i])), err_block=float(Fs / pc(R["lam_block_mid"][i]) - 1.0),
                            err_plate=float(Fs / pc(R["lam_plate_mid"][i]) - 1.0), Fxx=R["Fxx"][i], Fyy=R["Fyy"][i], wx=R["wx"][i], wy=R["wy"][i], shear=R["shear"][i],
                            Fzz=R["Fzz"][i], Fzz_sd=R["Fzz_sd"][i], ke_ie=float(R["ke"][i] / max(R["e_el"][i], 1e-30))))
        res["points"] = pts; res["max_err_block"] = float(max(abs(p["err_block"]) for p in pts)); res["max_lat_dev"] = float(max(max(abs(p["Fxx"] - 1), abs(p["Fyy"] - 1), abs(p["wx"] - 1), abs(p["wy"] - 1)) for p in pts))
        print("uni h %.1f cm %d lat %d | max err %.4f | lat dev %.4f | %s" % (1e3 * h, cm, lat, res["max_err_block"], res["max_lat_dev"], [round(p["err_block"], 4) for p in pts]))
    else:
        ld = np.arange(len(rows)) < nload; WL = float(-(R["F_plate"][ld] * R["dz"][ld]).sum()); WU = float((R["F_plate"][~ld] * R["dz"][~ld]).sum())
        res.update(W_load=WL, W_unload=WU, D=1.0 - WU / WL, D_ana=(1 - MAT["hh"]) * MAT["hs"] / (MAT["hs"] + 1), w_red_end=float(R["w_red"][-1]), e_el_end=float(R["e_el"][-1]),
                   D_ledger=float(R["w_red"][-1] - R["e_el"][-1]) / float(R["w_red"][nload - 1]))
        print("cyc h %.1f cm %d lat %d | D %.4f (plate work) %.4f (ledger) | analytic %.4f" % (1e3 * h, cm, lat, res["D"], res["D_ledger"], res["D_ana"]))
    return res, sec


# ============================================================================================================================ M0.2 shear
def run_shear(h, T=0.1):
    import warp as wp
    S, Hb = block((0.06, 0.06, 0.06), h); P = M.make_parts(S, np.eye(3), [0.0, 0.0, 0.03])
    sim = M.MPM(h, P, [EL], [dict(cmf=0, cms=0, g=(0.0, 0.0, 0.0))], mass=rho_ref() * S["V"].sum(), ext=[0.13, 0.07, 0.07], mass_scaling=False, vmax=1.0)
    gd = 1.0 / T; V = np.zeros((1, 4, 3), np.float32); V[0, 1] = (0.0, 0.0, gd); sim.Vfield = wp.array(V, dtype=wp.vec3, device=sim.device); rows = []; t0 = time.time()
    for k in range(1, 5):
        sim.advance(T / 4); gam = 0.25 * k; Fm = sim.F.numpy().astype(float); Pm = sim.Pst.numpy().astype(float); Fe = np.eye(3); Fe[0, 2] = gam
        U, s, Vt = np.linalg.svd(Fe); w1 = M.law1_np(s, EL["sp"], EL["ep"], EL["eta"], EL["dd"], E0)[0]; Pe = U @ np.diag(w1) @ Vt; se = Pe @ Fe.T / np.linalg.det(Fe)
        sg = np.einsum("nij,nkj->nik", Pm, Fm) / np.linalg.det(Fm)[:, None, None]; sm = sg.mean(0); sc = np.abs(se).max()
        rows.append(dict(gamma=gam, F_err_max=float(np.abs(Fm - Fe).max()), sxz=float(sm[0, 2]), sxz_exact=float(se[0, 2]), err_sxz=float(sm[0, 2] / se[0, 2] - 1.0),
                         err_all=float(np.abs(sm - se).max() / sc), sd_rel=float(sg.std(0).max() / sc), sigma=sm, sigma_exact=se))
    sec = time.time() - t0; res = dict(test="shear", h=h, n=len(P["x"]), dt=sim.dt0, steps=sim.nstep, sec=sec, rows=rows, max_err=float(max(max(abs(r["err_sxz"]), r["err_all"]) for r in rows)))
    print("shear h %.1f | max err %.5f | %s" % (1e3 * h, res["max_err"], [(r["gamma"], round(r["err_sxz"], 5), round(r["F_err_max"], 6)) for r in rows]))
    return res, sec


# ============================================================================================================================ M0.3
def place_dice(S, R0, c, v=(0, 0, 0), w=(0, 0, 0)):
    P = M.make_parts(S, R0, c); x = P["x"]; vel = np.asarray(v, float) + np.cross(np.asarray(w, float), x - np.asarray(c, float))
    return P, vel, np.tile(skew(np.asarray(w, float)), (len(x), 1, 1))


def run_flight(h, T=0.3, nrec=30):
    S = dice(h); w = 10.0 * np.array([0.36, 0.48, 0.80]); v = np.array([1.0, 0.0, 0.0]); c0 = np.array([0.2, 0.2, 0.2]); P, vel, Cm = place_dice(S, np.eye(3), c0, v, w)
    sim = M.MPM(h, P, [EL], [dict(cmf=0, cms=0, g=(0.0, 0.0, 0.0))], ext=[0.29, 0.29, 0.29], mass_scaling=False, vmax=3.0); sim.set_state(v=vel, C=Cm)
    rows = []; t0 = time.time(); sim.advance(sim.dt0 * 2); st = sim.state()[0]; Mt = 0.140
    ref = dict(p=st["p"], L=st["L"] - np.cross(st["com"], st["p"]), ke=st["ke"])
    for k in range(nrec):
        sim.advance(T / nrec); st = sim.state()[0]; Lc = st["L"] - np.cross(st["com"], st["p"])
        rows.append(dict(t=sim.t, p=st["p"], Lc=Lc, ke=st["ke"], e_el=st["e_el"], dp=float(np.linalg.norm(st["p"] - ref["p"]) / np.linalg.norm(ref["p"])),
                         dL=float(np.linalg.norm(Lc - ref["L"]) / np.linalg.norm(ref["L"])), dke=float(st["ke"] / ref["ke"] - 1.0), sp=float(st["e_el"] / ref["ke"]), jmin=st["jmin"]))
    sec = time.time() - t0
    res = dict(test="flight", h=h, n=len(P["x"]), dt=sim.dt0, steps=sim.nstep, sec=sec, ref=ref, rows=rows, dp_max=max(r["dp"] for r in rows), dL_max=max(r["dL"] for r in rows),
               dke_end=rows[-1]["dke"], spur_max=max(r["sp"] for r in rows), ke0=ref["ke"], L0=float(np.linalg.norm(ref["L"])))
    print("flight h %.1f | dp %.2e dL %.2e dKE %.2e spurious strain / KE %.2e" % (1e3 * h, res["dp_max"], res["dL_max"], res["dke_end"], res["spur_max"]))
    return res, sec


def run_vib(h, lam=0.9, T=0.2, nrec=100, ccfl=0.3):
    S = dice(h); c0 = np.array([0.2, 0.2, 0.2]); P = M.make_parts(S, np.eye(3), c0); x = P["x"].copy(); x[:, 2] = c0[2] + lam * (x[:, 2] - c0[2])
    F0 = np.tile(np.diag([1.0, 1.0, lam]), (len(x), 1, 1)); P["x"] = x
    sim = M.MPM(h, P, [EL], [dict(cmf=0, cms=0, g=(0.0, 0.0, 0.0))], ext=[0.20, 0.20, 0.20], mass_scaling=False, vmax=5.0, ccfl=ccfl); sim.set_state(F=F0)
    e0 = float((S["V"] * M.law1_np(np.array([lam]), EL["sp"], EL["ep"], EL["eta"], EL["dd"], E0)[2][0]).sum()); rows = []; t0 = time.time()
    for k in range(nrec):
        sim.advance(T / nrec, adapt=True); st = sim.state()[0]
        rows.append(dict(t=sim.t, ke=st["ke"], e_el=st["e_el"], e=st["ke"] + st["e_el"], de=float((st["ke"] + st["e_el"]) / e0 - 1.0), jmin=st["jmin"], dmax=st["dmax"], n_frac=st["n_frac"], cmax=st["cmax"]))
    sec = time.time() - t0
    res = dict(test="vib", h=h, lam=lam, n=len(P["x"]), dt=sim.dt0, steps=sim.nstep, sec=sec, e0=e0, rows=rows, de_end=rows[-1]["de"], de_min=min(r["de"] for r in rows),
               de_at=[(r["t"], r["de"]) for r in rows[9::10]])
    print("vib h %.1f | E0 %.4f J | energy change at 0.2 s %.4f | history %s" % (1e3 * h, e0, res["de_end"], [round(r["de"], 4) for r in rows[9::10]]))
    return res, sec


def run_edrop(h, cm, T=0.20, dtr=0.0005, mat=None, mu=0.0, kdrag=0.0, full=False):
    st0 = d1_state(); S = dice(h); P, vel, Cm = place_dice(S, st0["R"], st0["c"], st0["v"], st0["w"]); g = st0["g_eff"]
    sim = M.MPM(h, P, [mat or EL], [dict(mu_f=mu, cmf=cm, cms=0, g=(0.0, 0.0, -g))], ext=[0.30, 0.30, 0.30], mass_scaling=False, vmax=6.0)
    sim.zf = st0["zf"]; sim.kdrag = kdrag; sim.set_state(v=vel, C=Cm); rows = []; t0 = time.time(); Mt = 0.140; e_ref = None
    for k in range(int(round(T / dtr))):
        sim.advance(dtr, adapt=True); f = sim.take_forces()[0]; s = sim.state()[0]; vc = s["p"] / s["gmass"]; Lc = s["L"] - np.cross(s["com"], s["p"])
        e = dict(t=sim.t, com=s["com"], v=vc, Lc=Lc, ke=s["ke"], e_el=s["e_el"], e_pen=s["e_pen"], pot=Mt * g * s["com"][2], Fz=float(f[2, 2]), Fxy=f[2, :2], jmin=s["jmin"],
                 cmax=s["cmax"], w_int=s["w_int"], w_red=s["w_red"], lg=s["lg"], dt=sim.dt, dmax=s["dmax"], n_frac=s["n_frac"], tq_n=f[3], tq_t=f[4], madd=s["madd"])
        e["etot"] = e["ke"] + e["e_el"] + e["e_pen"] + e["pot"] + float(s["lg"][:2].sum())               # elastic ledger: stored energy from the energy function
        e["etot_w"] = e["ke"] + s["w_int"] + e["e_pen"] + e["pot"] + float(s["lg"][:2].sum())             # general ledger: cumulative stress work instead
        rows.append(e)
    sec = time.time() - t0; Fz = np.array([r["Fz"] for r in rows]); on = np.where(Fz > 1e-6)[0]; res = dict(test="edrop", h=h, cm=cm, n=len(P["x"]), sec=sec, steps=sim.nstep, start=st0)
    if len(on):
        gaps = np.where(np.diff(on) > 6)[0]; i1 = int(on[gaps[0]] if len(gaps) else on[-1]); i0 = int(on[0]); ia = min(i1 + 4, len(rows) - 1); ib = max(i0 - 1, 0)
        ea = rows[ia]; eb = rows[ib]; e0 = rows[0]
        res.update(t_contact_ms=[1e3 * rows[i0]["t"], 1e3 * rows[i1]["t"]], v_pre=eb["v"], v_post=ea["v"], vz_post=float(ea["v"][2]), Jn=float(Fz[i0:i1 + 1].sum() * dtr),
                   Jt=(np.array([r["Fxy"] for r in rows[i0:i1 + 1]]).sum(0) * dtr), Fz_max=float(Fz.max()),
                   closure=float((ea["etot"] - e0["etot"]) / e0["ke"]), closure_end=float((rows[-1]["etot"] - e0["etot"]) / e0["ke"]),
                   closure_w=float((ea["etot_w"] - e0["etot_w"]) / e0["ke"]), fric_loss=float(ea["lg"][:2].sum()), ke_pre=eb["ke"], ke_post=ea["ke"], e_el_post=ea["e_el"],
                   jmin=float(min(r["jmin"] for r in rows)), dt_min=float(min(r["dt"] for r in rows)), n_frac_max=int(max(r["n_frac"] for r in rows)),
                   w_spin_post=(np.linalg.solve(inertia(S, st0["R"]), ea["Lc"])).tolist())
        print("edrop h %.1f cm %d | contact %.1f-%.1f ms | vz %.3f -> %.3f | closure %.4f (end %.4f) | Jn %.4f | jmin %.3f | dt_min %.2e" % (
            1e3 * h, cm, res["t_contact_ms"][0], res["t_contact_ms"][1], eb["v"][2], ea["v"][2], res["closure"], res["closure_end"], res["Jn"], res["jmin"], res["dt_min"]))
    res["rows"] = rows if full else rows[::2]
    return res, sec


def inertia(S, R0):
    X = S["X"]; m = S["V"] * (0.140 / S["V"].sum()); Ib = (m[:, None, None] * ((X ** 2).sum(1)[:, None, None] * np.eye(3) - X[:, :, None] * X[:, None, :])).sum(0)
    return np.asarray(R0) @ Ib @ np.asarray(R0).T


# ============================================================================================================================ M0.4
def run_onset(h, cm, delta=0.0, v=0.2, gap0=0.001, travel=0.003, dtr=1.0e-4):
    dims = (0.06, 0.06, 0.06); S, Hb = block(dims, h); zf = delta * h; P = M.make_parts(S, np.eye(3), [0.0, 0.0, zf + Hb[2]]); ztop = zf + dims[2]
    sim = M.MPM(h, P, [EL], [dict(mu_f=0.3, mu_end=0.5, mu_side=0.0, cmf=2, cms=cm, g=(0.0, 0.0, 0.0))], mass=rho_ref() * S["V"].sum(), ext=[0.07, 0.07, 0.07], mass_scaling=False, vmax=0.5)
    sim.zf = zf; rows = []; z = ztop + gap0; t0 = time.time()
    for k in range(int(round(travel / (v * dtr)))):
        z1 = z - v * dtr; sim.advance(dtr, (0, 0, z), (0, 0, z1)); f = sim.take_forces()[0]; rows.append((0.5 * (z + z1) - ztop, float(f[0, 2] + f[1, 2]))); z = z1
    sec = time.time() - t0; R = np.array(rows); dep = -R[:, 0]; F = R[:, 1]; i = int(np.argmax(F > 0.05)) if (F > 0.05).any() else -1
    thr = float(R[i, 0]) if i >= 0 else None; m = (F > 0.2) & (F < 1.0) & (np.arange(len(F)) >= i); fit = None
    if m.sum() >= 3:
        a, b = np.polyfit(dep[m], F[m], 1); fit = float(b / a)                                                # tip height above the top face where the fitted line reaches 0
    res = dict(test="onset", h=h, cm=cm, delta=delta, n=len(P["x"]), dt=sim.dt0, sec=sec, steps=sim.nstep, offset_thr_mm=None if thr is None else 1e3 * thr,
               offset_fit_mm=None if fit is None else 1e3 * fit, F_at_1mm=float(np.interp(0.001, dep, F)), F_at_2mm=float(np.interp(0.002, dep, F)), curve=R[::2])
    print("onset h %.1f cm %d delta %.2f | offset (threshold 0.05 N) %s mm | (line fit) %s mm | F(1 mm) %.3f N F(2 mm) %.3f N" % (
        1e3 * h, cm, delta, None if thr is None else round(1e3 * thr, 3), None if fit is None else round(1e3 * fit, 3), res["F_at_1mm"], res["F_at_2mm"]))
    return res, sec


def run_rest(h, cm, delta=0.0, lift=0.002, T=0.4, damp=30.0):
    S = dice(h); zf = delta * h; c0 = np.array([0.2, 0.2, zf + G5["H"][2] + lift]); P = M.make_parts(S, np.eye(3), c0)
    sim = M.MPM(h, P, [MAT], [dict(mu_f=0.3, cmf=cm, cms=0, g=(0.0, 0.0, -9.81))], ext=[0.18, 0.18, 0.18], vmax=1.0); sim.zf = zf; t0 = time.time()
    sim.advance(T, damp=damp); sim.take_forces(); sim.advance(0.05); f = sim.take_forces()[0]; st = sim.state()[0]; xs = sim.surface_points(); sd = P["sd"]; n = np.linalg.norm(sd, axis=1)
    bot = np.where(P["surf"] & (sd[:, 2] < -0.9 * n) & (np.hypot(P["Xb"][:, 0], P["Xb"][:, 1]) < 0.03))[0]; sec = time.time() - t0
    res = dict(test="rest", h=h, cm=cm, delta=delta, n=len(P["x"]), sec=sec, steps=sim.nstep, gap_surface_mm=1e3 * float(xs[bot, 2].mean() - zf), gap_min_mm=1e3 * float(xs[P["surf"], 2].min() - zf),
               dz_com_mm=1e3 * float(st["com"][2] - (zf + G5["H"][2])), F_floor=float(f[2, 2]), weight=0.140 * 9.81, ke=st["ke"], madd=st["madd"], jmin=st["jmin"])
    print("rest h %.1f cm %d delta %.2f | gap of the bottom face (centre) %.3f mm | lowest surface point %.3f mm | COM height change %.3f mm | floor force %.4f N (weight %.4f)" % (
        1e3 * h, cm, delta, res["gap_surface_mm"], res["gap_min_mm"], res["dz_com_mm"], res["F_floor"], res["weight"]))
    return res, sec


def run_incline(h, cm, T=0.25, dtr=0.005):
    import warp as wp
    dims = (0.06, 0.06, 0.03); S, Hb = block(dims, h); cases = []
    for mu in (0.3, 0.6):
        tc = math.atan(mu); cases += [dict(mu=mu, th=tc * q, kind="crit") for q in (0.90, 0.95, 1.05, 1.10)] + [dict(mu=mu, th=tc + math.radians(10.0), kind="slide")]
    ni = len(cases); P = M.make_parts(S, np.eye(3), [0.0, 0.0, Hb[2]], n_inst=ni)
    sim = M.MPM(h, P, [EL] * ni, [dict(mu_f=c["mu"], cmf=cm, cms=0, g=(0.0, 0.0, -9.81)) for c in cases], mass=rho_ref() * S["V"].sum(), ext=[0.13, 0.07, 0.04], mass_scaling=False, vmax=1.5)
    t0 = time.time(); sim.advance(0.1, damp=60.0); cp = sim.cp.numpy()
    for k, c in enumerate(cases):
        cp[k, 5:8] = (9.81 * math.sin(c["th"]), 0.0, -9.81 * math.cos(c["th"]))
    sim.cp.assign(wp.array(cp, dtype=float, device=sim.device)); st = sim.state(); x0 = [s["com"][0] for s in st]; tt = []; xx = []
    for j in range(int(round(T / dtr))):
        sim.advance(dtr); st = sim.state(); tt.append((j + 1) * dtr); xx.append([s["com"][0] - x0[k] for k, s in enumerate(st)])
    sec = time.time() - t0; tt = np.array(tt); xx = np.array(xx); m = tt >= 0.05; out = []
    for k, c in enumerate(cases):
        a = float(2.0 * np.polyfit(tt[m], xx[m, k], 2)[0]); aa = 9.81 * (math.sin(c["th"]) - c["mu"] * math.cos(c["th"]))
        out.append(dict(c, theta_deg=math.degrees(c["th"]), a_fit=a, a_ana=aa, slid_mm=1e3 * float(xx[-1, k]), slides=bool(xx[-1, k] > 0.0005 and a > 0.05 * 9.81 * math.sin(c["th"])),
                        err=(a / aa - 1.0) if c["kind"] == "slide" else None, x=xx[:, k]))
    res = dict(test="incline", h=h, cm=cm, n=len(P["x"]), sec=sec, steps=sim.nstep, cases=out, t=tt)
    for mu in (0.3, 0.6):
        cs = [o for o in out if o["mu"] == mu]
        print("incline h %.1f cm %d mu %.1f | slides at theta/theta_c 0.90 0.95 1.05 1.10: %s | slid mm %s | slide accel %.3f (analytic %.3f, err %.3f)" % (
            1e3 * h, cm, mu, [o["slides"] for o in cs[:4]], [round(o["slid_mm"], 2) for o in cs[:4]], cs[4]["a_fit"], cs[4]["a_ana"], cs[4]["err"]))
    return res, sec


def run_hard(h, cm, v0=1.0, T=0.004, dtr=2.0e-5, scale=100.0):
    dims = (0.06, 0.06, 0.03); S, Hb = block(dims, h); mus = (0.0, 0.3, 1.0); ni = len(mus); P = M.make_parts(S, np.eye(3), [0.0, 0.0, Hb[2] + 0.0002], n_inst=ni)
    mat = dict(EL, sp=EL["sp"] * scale)
    sim = M.MPM(h, P, [mat] * ni, [dict(mu_f=mu, cmf=cm, cms=0, g=(0.0, 0.0, -9.81)) for mu in mus], mass=rho_ref() * S["V"].sum(), ext=[0.07, 0.07, 0.04], mass_scaling=False, vmax=3.0)
    sim.set_state(v=np.tile([0.0, 0.0, -v0], (len(P["x"]), 1))); rows = []; t0 = time.time()
    for j in range(int(round(T / dtr))):
        sim.advance(dtr, adapt=True); f = sim.take_forces(); st = sim.state(); rows.append([[s["p"][2] / s["gmass"], f[k, 2, 2], s["ke"], s["e_el"]] for k, s in enumerate(st)])
    sec = time.time() - t0; R = np.array(rows); out = []
    for k, mu in enumerate(mus):
        Fz = R[:, k, 1]; on = np.where(Fz > 1e-6)[0]; i1 = int(on[-1]) if len(on) else 0; ia = min(i1 + 3, len(R) - 1)
        out.append(dict(mu=mu, vz=float(R[ia, k, 0]), t_sep_ms=1e3 * (i1 + 1) * dtr, vz_end=float(R[-1, k, 0]), Fz_max=float(Fz.max()), ke_end=float(R[-1, k, 2]), e_el_end=float(R[-1, k, 3])))
    res = dict(test="hard", h=h, cm=cm, n=len(P["x"]), sec=sec, steps=sim.nstep, dt=sim.dt, cases=out, spread=float(max(o["vz"] for o in out) - min(o["vz"] for o in out)))
    print("hard h %.1f cm %d | rebound vz %s | spread %.4f m/s | separation at %s ms" % (1e3 * h, cm, [round(o["vz"], 4) for o in out], res["spread"], [round(o["t_sep_ms"], 2) for o in out]))
    return res, sec


def run_speed(h, ni=1, nstep=300, ppc=2):
    S = dice(h, ppc); P = M.make_parts(S, np.eye(3), [0.2, 0.2, G5["H"][2]], n_inst=ni)
    sim = M.MPM(h, P, [MAT] * ni, [dict(mu_f=0.3, mu_end=0.5, cmf=2, cms=2, g=(0.0, 0.0, -9.81))] * ni, ext=[0.19, 0.19, 0.19], vmax=1.0)
    sim.advance(sim.dt0 * 20); import warp as wp; wp.synchronize(); t0 = time.time(); sim.advance(sim.dt0 * nstep); wp.synchronize(); sec = time.time() - t0
    res = dict(test="speed", h=h, n_inst=ni, ppc=ppc, n=len(P["x"]), dims=sim.dims, dt=sim.dt0, sec=sec, steps=nstep, psteps_per_s=len(P["x"]) * nstep / sec, ms_per_step=1e3 * sec / nstep)
    print("speed h %.1f n_inst %d ppc %d | %d particles, grid %s | %.2f ms / step | %.1f M particle steps / s | dt %.2f us" % (
        1e3 * h, ni, ppc ** 3, len(P["x"]), sim.dims, res["ms_per_step"], 1e-6 * res["psteps_per_s"], 1e6 * sim.dt0))
    return res, sec


if __name__ == "__main__":
    test = sys.argv[1]; a = sys.argv[2:]; h = 1e-3 * float(a[0]); t0 = time.time()
    if test in ("uni", "cyc"):
        cm = int(a[1]); lat = int(a[2]) if len(a) > 2 else 0; kw = {}
        if len(a) > 5:
            kw["dims"] = tuple(1e-3 * float(u) for u in a[3:6])
        if len(a) > 6:
            kw["v"] = float(a[6])
        res, sec = run_uni(h, cm, lat, cyc=(test == "cyc"), **kw); tag = f"{test}_h{a[0]}_c{cm}_l{lat}" + ("_" + "x".join(a[3:6]) if len(a) > 5 else "")
    elif test == "shear":
        res, sec = run_shear(h); tag = f"shear_h{a[0]}"
    elif test == "flight":
        res, sec = run_flight(h); tag = f"flight_h{a[0]}"
    elif test == "vib":
        lam = float(a[1]) if len(a) > 1 else 0.9; cc = float(a[2]) if len(a) > 2 else 0.3; res, sec = run_vib(h, lam, ccfl=cc); tag = f"vib_h{a[0]}" + (f"_l{a[1]}" if len(a) > 1 else "") + (f"_c{a[2]}" if len(a) > 2 else "")
    elif test == "edrop":
        res, sec = run_edrop(h, int(a[1])); tag = f"edrop_h{a[0]}_c{a[1]}"
    elif test == "onset":
        dl = float(a[2]) if len(a) > 2 else 0.0; res, sec = run_onset(h, int(a[1]), dl); tag = f"onset_h{a[0]}_c{a[1]}_d{a[2] if len(a) > 2 else 0}"
    elif test == "rest":
        dl = float(a[2]) if len(a) > 2 else 0.0; res, sec = run_rest(h, int(a[1]), dl); tag = f"rest_h{a[0]}_c{a[1]}_d{a[2] if len(a) > 2 else 0}"
    elif test == "incline":
        res, sec = run_incline(h, int(a[1])); tag = f"incline_h{a[0]}_c{a[1]}"
    elif test == "hard":
        res, sec = run_hard(h, int(a[1])); tag = f"hard_h{a[0]}_c{a[1]}"
    elif test == "speed":
        ni = int(a[1]) if len(a) > 1 else 1; ppc = int(a[2]) if len(a) > 2 else 2; res, sec = run_speed(h, ni, ppc=ppc); tag = f"speed_h{a[0]}_n{ni}_p{ppc}"
    jdump(res, f"{OUT}/t_{tag}.json")
    tlog(f"mpm_tests.py {test} {' '.join(a)} | {sec:.0f} s | wall {time.time() - t0:.0f} s | n {res.get('n')} | steps {res.get('steps')} | {time.strftime('%H:%M')}")
