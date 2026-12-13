"""Stage 5 simulation runs. Products: ~/r2s_pokeflex/stage5/out. Production code, raw data and stages 0-4 are not modified:
the stage 4 driver s4_runs is imported as a module (its own MODE is 'none') and only its output folder and mesh loader are redirected here.
    python s5_runs.py mesh5a TAKE LEVEL [GEO]   5A.1 mesh: refinement region R of TAKE (stick-axis distance <= 85 mm, above the deepest tip - 20 mm)
                                                at LEVEL in {9, 6, 45, 3} (3 = 4.5 mm in R and 3 mm within 30 mm of a stick axis); 9 mm outside R
    python s5_runs.py spec5a                    out/spec_a5.json: M1-M4 with the stage 4 stress scales (no refit)
    python s5_runs.py meshg5                    5B: out/mesh_g5.npz, uniform 9 mm mesh of the g5 shape (g4 lengths, r and p of out/geo5.json)
    python s5_runs.py timing NAME TAKE MESH NF  the take from its start up to NF frames past the first poke's start; wall time per simulated frame
    python s5_runs.py take NAME TAKE MESH       continuous take, every candidate of out/spec_NAME.json as one instance (stage 4 protocol);
                                                env RF_MM (stick edge rounding, mm) and MUBF (background modulus / E0) for 5A.4, default 0
    python s5_runs.py reg5 NAME TAKE MESH NF    regression: the stage 5 and stage 4 kernels on the same short run (forces and positions compared)
    python s5_runs.py meshpt GEO NAME X Y Z      5D.1: GEO mesh with 4.5 mm spacing within 40 mm of the body-frame point (X, Y, Z) mm, 9 mm beyond
                                                 (linear over 25 mm) -> out/mesh_GEO_NAME.npz
    python s5_runs.py drop5 NAME [K N]          drops of out/dspec_NAME.json (the stage 4 drop runner; per case: mesh, material, mu_f, sub_cap
                                                 (default 8, as stage 4), rotvec (world attitude perturbation), start (c, v, R, w, j0 override))
Meshes are looked up in stage5/out first, then stage4/out. A mesh file carrying an exponent P != 2 has superelliptic edges and corners
(p-norm rounding, 5B); the rounded-box distance used by the pose fits and the mesher is then replaced by its p-norm form.
T6 and T7 are never loaded here (s4_runs.setup4 asserts the development takes).
"""
import os, sys, json, time, numpy as np
HOME = os.path.expanduser("~/r2s_pokeflex"); S5 = HOME + "/stage5"; OUT = S5 + "/out"; S4 = HOME + "/stage4"; OUT4 = S4 + "/out"; S1 = HOME + "/stage1"
os.makedirs(OUT, exist_ok=True)
MODE = sys.argv[1] if len(sys.argv) > 1 else "none"
_argv = sys.argv; sys.argv = ["s4_runs.py", "none"]; sys.path[:0] = [S5, S4, S1]
import s4_runs as R4
sys.argv = _argv
if os.environ.get("S5VAR", "1") == "1":                                                                # stage 5 kernel (gen_s5var.py); S5VAR=0: the stage 4 one
    import s5_var as S5V
    R4.S4V = S5V
R4.OUT = OUT                                                                                            # timing log and products go to stage 5
R = R4.R; DS = R4.DS; DD = R.DD; jdump = R4.jdump; tlog = R4.tlog
P_EXP = [2.0]
_rbox_orig = DD.rbox_sdf


def sbox_sdf(q, h, r):
    """Rounded box with p-norm (superelliptic) edges and corners of size r; p = 2 is the circular rounding of drop_data.rbox_sdf.
    For p != 2: f = ||max(a, 0)||_p + min(max(a), 0) - r, a = |q| - (h - r), returned as f / |grad f| (first-order distance, = f on the faces;
    the same function as s5_geo.sdfn, used for the pose fits of the takes and drops and by the mesher)."""
    p = P_EXP[0]
    if p == 2.0:
        return _rbox_orig(q, h, r)
    q = np.atleast_2d(q); a = np.abs(q) - (h - r); m = np.maximum(a, 0.0); n = (m ** p).sum(1) ** (1.0 / p); f = n + np.minimum(a.max(1), 0.0) - r
    g = np.ones(len(q)); k = n > 0
    g[k] = np.sqrt((m[k] ** (2 * (p - 1))).sum(1)) / n[k] ** (p - 1)
    return f / np.maximum(g, 1e-12)


DD.rbox_sdf = sbox_sdf
DS.rbox_sdf = sbox_sdf


def set_p(p):
    P_EXP[0] = float(p)


def mesh(key):
    if key == "u9":
        set_p(2.0); return R.V9, R.T9, R.tri9, np.asarray(R.H, float), float(R.RAD)
    fn = f"{OUT}/mesh_{key}.npz" if os.path.exists(f"{OUT}/mesh_{key}.npz") else f"{OUT4}/mesh_{key}.npz"
    M = np.load(fn); set_p(float(M["P"]) if "P" in M.files else 2.0)
    return M["V"], M["T"], M["tri"], M["H"].astype(float), float(M["RAD"])


R4.mesh = mesh


class RegionField:
    """Size field of 5A.1. Inside R (perpendicular distance to a stick axis <= rad and body z >= zlow): h_in, or h_core within r_core of an
    axis; outside R the spacing grows linearly to h_out over `width`. Body-frame axes: points c_k, unit directions u_k."""
    def __init__(self, cs, us, zlow, h_in, h_out=0.009, width=0.025, rad=0.085, h_core=None, r_core=0.030, w_core=0.010):
        self.c = np.asarray(cs, float); self.u = np.asarray(us, float); self.zl = float(zlow); self.hi, self.ho, self.w, self.rad = h_in, h_out, width, rad
        self.hc, self.rc, self.wc = h_core, r_core, w_core
        self.sf = h_core if h_core else h_in; self.sc = h_out

    def axdist(self, P):
        d = np.full(len(P), np.inf)
        for c, u in zip(self.c, self.u):
            v = P - c; d = np.minimum(d, np.linalg.norm(v - (v @ u)[:, None] * u[None], axis=1))
        return d

    def __call__(self, P):
        P = np.atleast_2d(P); da = self.axdist(P); dz = np.maximum(self.zl - P[:, 2], 0.0)
        out = np.hypot(np.maximum(da - self.rad, 0.0), dz)
        s = self.hi + (self.ho - self.hi) * np.clip(out / self.w, 0.0, 1.0)
        if self.hc:
            oc = np.hypot(np.maximum(da - self.rc, 0.0), dz)
            s = np.minimum(s, self.hc + (self.hi - self.hc) * np.clip(oc / self.wc, 0.0, 1.0))
        return s


def take_axes(n, src=f"{OUT4}/tk_bg42_T{{n}}.npz"):
    """Body-frame deepest tip and stick axis of every poke of take n, from the data pose of each poke (stage 4 g4 archive)."""
    Z = np.load(src.format(n=n)); f0 = int(Z["f0"]); runs = Z["runs"]; pnum = list(Z["pnum"]); tips = Z["tips"]; axes = Z["axes"]; out = []
    for j in range(len(runs)):
        p = int(pnum[j]); i0, i1 = map(int, runs[j]); k = np.arange(i0, i1 + 1) - f0; kd = int(k[np.argmin(tips[k, 2])])
        if f"poseR_p{p}" not in Z.files:
            continue
        Rp = np.asarray(Z[f"poseR_p{p}"], float); pp = np.asarray(Z[f"posep_p{p}"], float); ax = axes[kd] * np.sign(axes[kd][2]); ax = ax / np.linalg.norm(ax)
        out.append(dict(poke=p, tip=Rp.T @ (tips[kd] - pp), axis=Rp.T @ ax))
    return out


LEVELS = {"9": dict(h_in=0.009), "6": dict(h_in=0.006), "45": dict(h_in=0.0045), "3": dict(h_in=0.0045, h_core=0.003)}
RF = float(os.environ.get("RF_MM", "0")) / 1e3                                                          # 5A.4 (b): rounding of the stick end edge (m)
MUBF = float(os.environ.get("MUBF", "0"))                                                               # 5A.4 (a): background modulus / E0 of the first candidate


def run_batch5(key, X1, tips, axes, mats, anchors=None, win=None, n_run=None, zf=0.0, settle=0.2, V1=None):
    """R4.run_batch4 with the two 5A.4 options: stick edge rounding RF (run_poke_v4's rf) and the background modulus MUBF x E0 (s5_var.MUB)."""
    n = len(mats); sim, ti, ni, off = R4.batch_sim(key, n); X0 = np.concatenate([X1 + off[k] for k in range(n)]); L = R4.mat_lists(mats)
    m0 = mats[0]; e0 = m0["hmu"] * (1.0 / m0["ha"] + m0.get("eta", 0.0)) if int(m0.get("law", 0)) == 1 else 2.0 * m0["hmu"]
    R4.S4V.MUB[0] = MUBF * e0
    try:
        return R4.S4V.run_poke_v4(sim, X0, tips, axes, V1=V1, n_inst=n, tinst=ti, ninst=ni, off=off, mat=2, hmu=L["hmu"], ha=L["ha"], gterms=L["gterms"], taus=R4.TAUS,
                                  kA=R4.KA, zeta=R4.ZETA, settle=settle, anchors=anchors, win=win, n_run=n_run, z_floor=zf, dt_target=R4.DT_T, law=L["law"],
                                  eta=L["eta"], dd=L["dd"], et=L["et"], hh=L["hh"], hs=L["hs"], rf=RF)
    finally:
        R4.S4V.MUB[0] = 0.0

if MODE == "mesh5a":
    import s1_mesh as SM
    n, lev = int(sys.argv[2]), sys.argv[3]; geo = sys.argv[4] if len(sys.argv) > 4 else "g4"
    G = np.load(f"{OUT}/mesh_{geo}.npz" if os.path.exists(f"{OUT}/mesh_{geo}.npz") else f"{OUT4}/mesh_{geo}.npz")
    H = G["H"].astype(float); RAD = float(G["RAD"]); Pe = float(G["P"]) if "P" in G.files else 2.0; set_p(Pe)
    ax = take_axes(n); zlow = min(a["tip"][2] for a in ax) - 0.020
    fld = RegionField([a["tip"] for a in ax], [a["axis"] for a in ax], zlow, **LEVELS[lev]); t0 = time.time()
    V, T, tri, inf = SM.variable_mesh(H, RAD, fld); inf["sec"] = time.time() - t0
    Xr = V[T]; vol = np.abs(np.linalg.det(np.transpose(Xr[:, 1:] - Xr[:, :1], (0, 2, 1)))) / 6.0
    cen = Xr.mean(1); inR = (fld.axdist(cen) <= 0.085) & (cen[:, 2] >= zlow)
    e = dict(inf, take=n, level=lev, geo=geo, P=Pe, H_mm=(1e3 * H).tolist(), RAD_mm=1e3 * RAD, volume_L=1e3 * vol.sum(), zlow_mm=1e3 * zlow,
             pokes=[dict(poke=a["poke"], tip_body_mm=(1e3 * a["tip"]).round(1).tolist(), axis_body=a["axis"].round(4).tolist()) for a in ax],
             tets_in_R=int(inR.sum()), vol_R_L=1e3 * float(vol[inR].sum()))
    key = f"{geo}R{lev}T{n}"
    np.savez_compressed(f"{OUT}/mesh_{key}.npz", V=V, T=T, tri=tri, H=H, RAD=RAD, P=Pe, info=json.dumps(e, default=float))
    jdump(e, f"{OUT}/mesh_{key}.json"); print(key, {k: e[k] for k in ("nodes", "tets", "tets_in_R", "vol_R_L", "zlow_mm", "sec", "min_alt_rel", "mean_edge_fine_mm")})

elif MODE == "meshpt":
    import s1_mesh as SM
    geo, nm = sys.argv[2], sys.argv[3]; pt = 1e-3 * np.array([float(x) for x in sys.argv[4:7]])
    G = np.load(f"{OUT}/mesh_{geo}.npz" if os.path.exists(f"{OUT}/mesh_{geo}.npz") else f"{OUT4}/mesh_{geo}.npz")
    H = G["H"].astype(float); RADg = float(G["RAD"]); Pe = float(G["P"]) if "P" in G.files else 2.0; set_p(Pe)

    class PtField:
        sf, sc = 0.0045, 0.009

        def __call__(self, P):
            d = np.linalg.norm(np.atleast_2d(P) - pt[None], axis=1); return 0.0045 + 0.0045 * np.clip((d - 0.040) / 0.025, 0.0, 1.0)
    t0 = time.time(); V, T, tri, inf = SM.variable_mesh(H, RADg, PtField())
    e = dict(inf, sec=time.time() - t0, geo=geo, P=Pe, point_mm=(1e3 * pt).tolist(), H_mm=(1e3 * H).tolist(), RAD_mm=1e3 * RADg)
    np.savez_compressed(f"{OUT}/mesh_{geo}_{nm}.npz", V=V, T=T, tri=tri, H=H, RAD=RADg, P=Pe, info=json.dumps(e, default=float)); jdump(e, f"{OUT}/mesh_{geo}_{nm}.json")
    print(geo, nm, {k: e[k] for k in ("nodes", "tets", "min_alt_rel", "sec")})

elif MODE == "drop5":
    name = sys.argv[2]; spec = json.load(open(f"{OUT}/dspec_{name}.json")); dp = R.drop_problem(); MESHC = {}; S3V = R4.S3V; KA = R4.KA; ZETA = R4.ZETA
    PK = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
    for ci, c in enumerate(spec["cases"]):
        fn = f"{OUT}/dr_{name}_{c['name']}.npz"
        if ci % PK[1] != PK[0] or os.path.exists(fn):
            continue
        key = c.get("mesh", "g5")
        if key not in MESHC:
            V, T, tri, Hm, RADm = mesh(key); MESHC[key] = (V, T, tri, Hm, RADm, P_EXP[0], DS.DropSim(V, T, 0.140, device=R.DEV, tri=tri))
        V, T, tri, Hm, RADm, Pm, ds = MESHC[key]; set_p(Pm)
        i = c["drop"] - 1; st = dict(dp.start[i])
        for k_, v_ in c.get("start", {}).items():
            st[k_] = int(v_) if k_ == "j0" else np.asarray(v_, float)
        nf = len(dp.drops[i]["pts"]) - int(st["j0"]); Rs = np.asarray(st["R"], float)
        if c.get("rotvec"):
            from scipy.spatial.transform import Rotation as Rot
            Rs = Rot.from_rotvec(c["rotvec"]).as_matrix() @ Rs
        law = int(c.get("law", 0)); E0c = 2 * c["hmu"] if law == 0 else c["hmu"] * (1.0 / c["ha"] + c.get("eta", 0.0))
        et = float(c.get("rt", 1.0)) * E0c if law == 1 else None; terms = [(c["g1"], 0.003), (c["g2"], 0.3)]; cap = int(c.get("sub_cap", 8))
        dt = min(0.4 * ds.dt_stable(max(R.E0, E0c), R.NU), S3V.S2V.contact_dt(ds, KA)[0], R.DT9); t0 = time.time()
        r = R4.S4V.run_drop_v4(ds, E0c, 0.0, terms, c["mu_f"], np.asarray(st["c"], float), Rs, np.asarray(st["v"], float), np.asarray(st["w"], float), nf,
                               z_floor=st["zf"], g_eff=dp.g_eff, kdrag=dp.k, dt=dt, cmode=1, kA=KA, zeta=ZETA, mat=1, hmu=c["hmu"], ha=c["ha"], sub_cap=cap, law=law,
                               eta=c.get("eta", 0.0), dd=c.get("dd", 0.0), et=et, hh=c.get("hh", 1.0), hs=c.get("hs", 1.0))
        sec = time.time() - t0; m = ds.masses(); X = r["x"]; Rr = np.zeros((nf, 3, 3)); cc = np.zeros((nf, 3))
        for k in range(nf):
            Rr[k], cc[k] = R.SV.rigid(X[k].astype(float), m, V)
        rc = r["rec"]; on = np.where(rc[:, 12] > 0)[0]; lo = max(int(on[0]) - 200, 0) if len(on) else 0; kpk = 1 + int(np.argmax(rc[:, 0])) // r["sub"]
        np.savez_compressed(fn, R=Rr, c=cc, rec_lo=lo, rec=rc[lo:], dts=r["dts"][lo:], sub=r["sub"], dt=r["dt"], M=r["M"], Xpk=X[min(kpk, nf - 1)], kpk=kpk, jrun=r["jrun"],
                            V=V, T=T, tri=tri, H=Hm, RAD=RADm, P=Pm, mesh=key, j0=st["j0"], zf=st["zf"], start_R=Rs, start_c=np.asarray(st["c"], float),
                            start_v=np.asarray(st["v"], float), start_w=np.asarray(st["w"], float), kA=KA, case=json.dumps(c), Ib=ds.inertia(),
                            sub_needed_max=r["sub_needed_max"], sub_cap=cap)
        tlog(f"s5_runs.py drop5 {name} {c['name']} | {sec:.0f} s | sub {r['sub']} need {int(r['sub_needed_max'])} cap {cap} | jmin {float(r['jrun'].min()):.3f} | {time.strftime('%H:%M')}")

elif MODE == "meshg5":
    import s1_mesh as SM
    G = json.load(open(f"{OUT}/geo5.json")); H = 0.5e-3 * np.asarray(G["L_mm"], float); RADg = 1e-3 * float(G["r_mm"]); Pe = float(G["p"]); set_p(Pe)

    class Const:
        sf = sc = 0.009

        def __call__(self, P):
            return np.full(len(np.atleast_2d(P)), 0.009)
    t0 = time.time(); V, T, tri, inf = SM.variable_mesh(H, RADg, Const()); Xr = V[T]; vol = np.abs(np.linalg.det(np.transpose(Xr[:, 1:] - Xr[:, :1], (0, 2, 1)))) / 6.0
    e = dict(inf, sec=time.time() - t0, geo="g5", P=Pe, H_mm=(1e3 * H).tolist(), RAD_mm=1e3 * RADg, volume_L=1e3 * vol.sum(), density=0.140 / vol.sum(),
             surf_sdf_max_mm=1e3 * float(np.abs(sbox_sdf(V[np.unique(tri)], H, RADg)).max()))
    np.savez_compressed(f"{OUT}/mesh_g5.npz", V=V, T=T, tri=tri, H=H, RAD=RADg, P=Pe, info=json.dumps(e, default=float)); jdump(e, f"{OUT}/mesh_g5.json")
    print("g5", {k: e[k] for k in ("nodes", "tets", "volume_L", "density", "surf_sdf_max_mm", "min_alt_rel")})

elif MODE == "spec5a":
    S = json.load(open(f"{OUT4}/an4_cv4_b32_b02_bg42.json"))["cands"]

    def scaled(t, **kw):
        cd = dict(S[t]["cand"]); cd["hmu"] = cd["hmu"] * S[t]["c"]; cd.pop("c_pass1", None); cd.update(kw); return cd
    M1 = scaled("H0.6s4g0", tag="M1"); cands = [M1, dict(M1, tag="M2", hh=1.0), dict(M1, tag="M3", rt=3.0), scaled("a18g0.05", tag="M4")]
    jdump(dict(cands=cands, note="stage 4 stress scales (pass 2 x c), no refit"), f"{OUT}/spec_a5.json"); print([(c["tag"], round(c["hmu"], 1)) for c in cands])

elif MODE == "timing":
    name, n, key, nf = sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]); cands = json.load(open(f"{OUT}/spec_{name}.json"))["cands"]
    s = R4.setup4(n, key); js = list(range(len(s["pnum"]))); f0 = s["f0"]; runs = s["runs"]; w0 = max(1, runs[0][0] - f0); n_run = w0 + nf; t0 = time.time()
    r = R4.run_batch4(key, s["X0"], s["tips"], s["axes"], cands, anchors=s["anchors"], win=(w0, w0 + nf - 1), n_run=n_run, zf=s["zf"], V1=s["V"])
    wall = time.time() - t0; full = runs[-1][1] - f0 + 7
    e = dict(name=name, take=n, mesh=key, frames=n_run, wall_s=wall, sim_wall_s=r["wall"], dt=r["dt"], sub=r["sub"], nsub=r["nsub"], madd_max=float(np.nanmax(r["madd_frac"])),
             frames_full=full, est_full_s=wall / n_run * full, failed=r["failed"].tolist())
    jdump(e, f"{OUT}/timing_{name}_{key}.json"); tlog(f"s5_runs.py timing {name} {n} {key} | {wall:.0f} s | {n_run} fr | est full {e['est_full_s']:.0f} s | madd {e['madd_max']:.4f} | {time.strftime('%H:%M')}")

elif MODE == "reg5":
    import s4_var as S4Vo, s5_var as S5V
    name, n, key, nf = sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]); cands = json.load(open(f"{OUT}/spec_{name}.json"))["cands"]
    s = R4.setup4(n, key); f0 = s["f0"]; runs = s["runs"]; w0 = max(1, runs[0][0] - f0); out = {}
    for lab, mod in (("v5", S5V), ("v4", S4Vo)):
        R4.S4V = mod
        try:
            r = R4.run_batch4(key, s["X0"], s["tips"], s["axes"], cands, anchors=s["anchors"], win=(w0, w0 + nf - 1), n_run=w0 + nf, zf=s["zf"], V1=s["V"])
            out[lab] = (r["F"], r["Xw"])
        except Exception as ex:
            out[lab] = repr(ex)
    R4.S4V = S5V
    if all(not isinstance(v, str) for v in out.values()):
        e = dict(F_maxdiff=float(np.abs(out["v5"][0] - out["v4"][0]).max()), X_maxdiff=float(np.abs(out["v5"][1] - out["v4"][1]).max()), identical=bool(np.array_equal(out["v5"][0], out["v4"][0]) and np.array_equal(out["v5"][1], out["v4"][1])))
    else:
        e = {k: (v if isinstance(v, str) else "ok") for k, v in out.items()}
    e.update(name=name, take=n, mesh=key, frames=w0 + nf); jdump(e, f"{OUT}/reg5_{name}_{key}.json"); print(e)

elif MODE == "take":
    name, n, key = sys.argv[2], int(sys.argv[3]), sys.argv[4]; fn = f"{OUT}/tk_{name}_T{n}.npz"; cands = json.load(open(f"{OUT}/spec_{name}.json"))["cands"]
    if not os.path.exists(fn):
        s = R4.setup4(n, key); js = [j for j, p in enumerate(s["pnum"]) if (n, p) not in R4.EXCL]; f0 = s["f0"]; runs = s["runs"]; t0 = time.time()
        w0 = max(1, runs[min(js)][0] - f0); w1 = runs[max(js)][1] - f0; n_run = min(len(s["tips"]), w1 + 7)
        r = run_batch5(key, s["X0"], s["tips"], s["axes"], cands, anchors=s["anchors"], win=(w0, w1), n_run=n_run, zf=s["zf"], V1=s["V"])
        R4.save_take4(r, s, js, fn, cands, n, key)
        np.savez_compressed(fn.replace(".npz", "_num.npz"), dt_frames=r["dt_frames"], sub_f=r["sub_f"], kt_frames=r["kt_frames"], sub_needed_max=r["sub_needed_max"],
                            sub_cap=r["sub_cap"], madd_frac=r["madd_frac"], kap=r["kap"], wmax=r["wmax"])
        tlog(f"s5_runs.py take {name} {n} {key} | {time.time() - t0:.0f} s | n_inst {len(cands)} | failed {r['failed'].tolist()} | madd {float(np.nanmax(r['madd_frac'])):.4f} | {time.strftime('%H:%M')}")
