"""joint0 common layer (wrapper only; phys/, stage0-5, mpm0 are imported read-only, nothing is written outside ~/r2s_pokeflex/joint0 and docs).
Truth: g5 9 mm mesh (stage5/out/mesh_g5.npz), material M1 of stage5/out/spec_b5L9.json, T1 stick trajectory and poses of s4_runs.setup4(1, 'g5').
T6 and T7 are never loaded (setup4 asserts the development takes; only take 1 and drop 1 are used here)."""
import os, sys, json, time, numpy as np
HOME = os.path.expanduser("~/r2s_pokeflex"); J0 = HOME + "/joint0"; OUT = J0 + "/out"; S5OUT = HOME + "/stage5/out"
os.makedirs(OUT, exist_ok=True)
_argv = sys.argv; sys.argv = ["s5_runs.py", "none"]; sys.path[:0] = [HOME + "/stage5"]
import s5_runs as S5
sys.argv = _argv
R4 = S5.R4; R = S5.R; DS = S5.DS; US = R4.US; S3V = R4.S3V
M1 = dict(json.load(open(f"{S5OUT}/spec_b5L9.json"))["cands"][0])
SPACING = 0.40


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


def truth():
    """setup4(1, 'g5') plus the surface triangles and the body axes that are vertical / along world x in the T1 placement."""
    s = R4.setup4(1, "g5"); V, T, tri, H, RAD = S5.mesh("g5"); s["tri"] = tri; R0 = np.asarray(s["poses"][0][0], float)
    az = int(np.argmax(np.abs(R0[2]))); rest = [i for i in range(3) if i != az]; ax = rest[int(np.argmax(np.abs(R0[0, rest])))]; ay = [i for i in range(3) if i not in (az, ax)][0]
    s["bax"] = dict(x=ax, y=ay, z=az, sx=float(np.sign(R0[0, ax])), sz=float(np.sign(R0[2, az]))); return s


def scaled(V, bax, sx=1.0, sz=1.0):
    f = np.ones(3); f[bax["x"]] = sx; f[bax["z"]] = sz; return V * f


def place(s, Vn, reseat=True):
    """World start positions of body-frame nodes Vn with the T1 start pose of the truth; reseat: lowered/raised onto the table (min z = z_floor);
    else the vertical shift of the truth placement is kept."""
    R0, p0 = s["poses"][0][:2]; X = Vn @ np.asarray(R0).T + np.asarray(p0); X[:, 2] += (s["zf"] - X[:, 2].min()) if reseat else s["lift"]; return X


def run_take(s, Vs, mats, reseat=None, stride=3):
    """One continuous T1 run with len(Vs) instances; instance k has rest nodes Vs[k] (same topology) and material mats[k].
    Every instance gets the mass 0.140 kg (node masses rescaled per instance; DropSim spreads one density over the whole batch)."""
    n = len(Vs); T = s["T"]; tri = s["tri"]; nv = len(s["V"]); reseat = [True] * n if reseat is None else reseat
    off = np.array([[0.0, k * SPACING, 0.0] for k in range(n)])
    Vb = np.concatenate([Vs[k] + off[k] for k in range(n)]); Tb = np.concatenate([T + k * nv for k in range(n)]); trib = np.concatenate([tri + k * nv for k in range(n)])
    ni = np.repeat(np.arange(n), nv).astype(np.int32); ti = np.repeat(np.arange(n), len(T)).astype(np.int32)
    sim = US.UniSim(Vb, Tb, 0.140 * n, device=R.DEV, tri=trib); vol_i = np.array([sim.vol[ti == k].sum() for k in range(n)]); m_raw = np.array([sim.m[ni == k].sum() for k in range(n)])
    for k in range(n):
        sim.m[ni == k] *= 0.140 / m_raw[k]; sim.m_skin[ni == k] *= 0.140 / sim.m_skin[ni == k].sum()
    X0 = np.concatenate([place(s, Vs[k], reseat[k]) + off[k] for k in range(n)]); L = R4.mat_lists(mats)
    f0 = s["f0"]; runs = s["runs"]; w0 = max(1, runs[0][0] - f0); w1 = runs[-1][1] - f0; n_run = min(len(s["tips"]), w1 + 7); t0 = time.time()
    R4.S4V.MUB[0] = 0.0
    r = R4.S4V.run_poke_v4(sim, X0, s["tips"], s["axes"], V1=s["V"], n_inst=n, tinst=ti, ninst=ni, off=off, mat=2, hmu=L["hmu"], ha=L["ha"], gterms=L["gterms"], taus=R4.TAUS,
                           kA=R4.KA, zeta=R4.ZETA, settle=0.2, anchors=s["anchors"], win=(w0, w1), n_run=n_run, z_floor=s["zf"], dt_target=R4.DT_T, law=L["law"],
                           eta=L["eta"], dd=L["dd"], et=L["et"], hh=L["hh"], hs=L["hs"], rf=0.0)
    wall = time.time() - t0; surf = np.unique(tri); fr = np.arange(w0, w1 + 1)
    kd = [int(np.arange(i0, i1 + 1)[np.argmin(s["tips"][i0 - f0:i1 - f0 + 1, 2])] - f0) for i0, i1 in runs]          # deepest-tip frame of each poke (take frame index)
    keep = sorted(set(list(range(w0, w1 + 1, stride)) + kd + [max(w0, i0 - f0 - 1) for i0, _ in runs]))
    Xs = np.stack([np.stack([r["Xw"][k - w0][ni == i][surf] - off[i] for k in keep]) for i in range(n)]).astype(np.float32)
    return dict(F=r["F"][:, :n_run], Xs=Xs, keep=np.array(keep), kd=np.array(kd), surf=surf, w0=w0, w1=w1, n_run=n_run, f0=f0, runs=np.array(runs), pnum=np.array(s["pnum"]),
                tips=s["tips"][:n_run], axes=s["axes"][:n_run], failed=r["failed"], madd=np.nanmax(r["madd_frac"], axis=1), wall=wall, dt=r["dt"], sub=r["sub"],
                vol=vol_i, m_raw=m_raw, V=np.stack(Vs), X0=np.stack([place(s, Vs[k], reseat[k]) for k in range(n)]), mats=json.dumps(mats), reseat=np.array(reseat),
                anchors=json.dumps({str(k): v for k, v in r["anchors"].items()}, default=float), tri=tri, zf=s["zf"])


def run_drop(Vn, c, tag, Hm, RADm, Pm):
    """Drop of case dict c (stage 5 runner, s5_runs 'drop5' block) on rest nodes Vn of the g5 topology; saved with the fields of the stage 5 drop files."""
    V0, T, tri, _, _ = S5.mesh("g5"); S5.set_p(Pm); dp = R.drop_problem(); KA = R4.KA; ZETA = R4.ZETA; ds = DS.DropSim(Vn, T, 0.140, device=R.DEV, tri=tri)
    i = c["drop"] - 1; st = dict(dp.start[i]); nf = len(dp.drops[i]["pts"]) - int(st["j0"]); Rs = np.asarray(st["R"], float)
    law = int(c.get("law", 0)); E0c = 2 * c["hmu"] if law == 0 else c["hmu"] * (1.0 / c["ha"] + c.get("eta", 0.0))
    et = float(c.get("rt", 1.0)) * E0c if law == 1 else None; terms = [(c["g1"], 0.003), (c["g2"], 0.3)]; cap = int(c.get("sub_cap", 8))
    dt = min(0.4 * ds.dt_stable(max(R.E0, E0c), R.NU), S3V.S2V.contact_dt(ds, KA)[0], R.DT9); t0 = time.time()
    r = R4.S4V.run_drop_v4(ds, E0c, 0.0, terms, c["mu_f"], np.asarray(st["c"], float), Rs, np.asarray(st["v"], float), np.asarray(st["w"], float), nf,
                           z_floor=st["zf"], g_eff=dp.g_eff, kdrag=dp.k, dt=dt, cmode=1, kA=KA, zeta=ZETA, mat=1, hmu=c["hmu"], ha=c["ha"], sub_cap=cap, law=law,
                           eta=c.get("eta", 0.0), dd=c.get("dd", 0.0), et=et, hh=c.get("hh", 1.0), hs=c.get("hs", 1.0))
    sec = time.time() - t0; m = ds.masses(); X = r["x"]; Rr = np.zeros((nf, 3, 3)); cc = np.zeros((nf, 3))
    for k in range(nf):
        Rr[k], cc[k] = R.SV.rigid(X[k].astype(float), m, Vn)
    rc = r["rec"]; on = np.where(rc[:, 12] > 0)[0]; lo = max(int(on[0]) - 200, 0) if len(on) else 0; kpk = 1 + int(np.argmax(rc[:, 0])) // r["sub"]
    fn = f"{OUT}/dr_j0_{tag}.npz"
    np.savez_compressed(fn, R=Rr, c=cc, rec_lo=lo, rec=rc[lo:], dts=r["dts"][lo:], sub=r["sub"], dt=r["dt"], M=r["M"], Xpk=X[min(kpk, nf - 1)], kpk=kpk, jrun=r["jrun"],
                        V=Vn, T=T, tri=tri, H=Hm, RAD=RADm, P=Pm, mesh="g5", j0=st["j0"], zf=st["zf"], start_R=Rs, start_c=np.asarray(st["c"], float),
                        start_v=np.asarray(st["v"], float), start_w=np.asarray(st["w"], float), kA=KA, case=json.dumps(c), Ib=ds.inertia(),
                        sub_needed_max=r["sub_needed_max"], sub_cap=cap, wall=sec, g_eff=dp.g_eff, rho=ds.rho)
    return fn, sec
