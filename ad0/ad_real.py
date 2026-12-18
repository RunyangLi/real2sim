"""ad0 on the PokeFlex FoamDice setup (cloud machine, ~/r2s_pokeflex/ad0). Real g5 mesh, real stick trajectories and start poses of the takes
(vbd0/scenarios/public.json), each poke simulated from the settled rest state (as v_fwd_exp's `segments`). Material: stable neo-Hookean + Kelvin-Voigt.
Synthetic observations from a neo-Hookean truth (force + noise, point clouds of the settled shape and of the poke frames + noise), so that the joint
geometry + material identification can be scored against the truth.

  python ad_real.py check            timing + adjoint vs finite differences on the real mesh (one poke)
  python ad_real.py run C|A [opts]   scenario C (start geometry = truth) or A (start geometry = G result of vbd0, else agent0's distorted mesh)
     opts: fit=1,2,3 hold=4 take=1 rounds=3 iters=10 dev=cuda:0
Writes ad0/out/<tag>.json, .npz and .log. Reads only; nothing outside ad0/ is written."""
import os, sys, json, time
import numpy as np
HOME = os.path.expanduser("~/r2s_pokeflex"); AD = HOME + "/ad0"; OUT = AD + "/out"; os.makedirs(OUT, exist_ok=True); os.makedirs(AD + "/run", exist_ok=True)
_argv = sys.argv; sys.argv = ["s5_runs.py", "none"]; sys.path[:0] = [HOME + "/stage5"]
import s5_runs as S5                                                                                   # mesh("g5"), R4 constants (read only)
sys.argv = _argv
sys.path[:0] = [AD]
import ad_geom as G, ad_sim as S, ad_problem as Pb
open(AD + "/run/pids.txt", "a").write(f"{os.getpid()}\t{time.strftime('%Y-%m-%d %H:%M:%S')}\tad_real {' '.join(sys.argv[1:])}\n")

opt = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a); DEV = opt.get("dev", "cuda:0"); TAKE = int(opt.get("take", 1))
PUB = json.load(open(HOME + "/vbd0/scenarios/public.json")); M = 0.140; SIG_F = 0.122; SIG_PC = 0.0025


def real_mesh():
    V, T, tri, H, RAD = S5.mesh("g5"); V = np.asarray(V, float); T = np.asarray(T, np.int64); tri = np.asarray(tri, np.int64)
    Xt = V[T]; vol = np.linalg.det(np.transpose(Xt[:, 1:] - Xt[:, :1], (0, 2, 1)))
    if (vol < 0).all():
        T = T[:, [0, 2, 1, 3]]
    assert (np.linalg.det(np.transpose(V[T][:, 1:] - V[T][:, :1], (0, 2, 1))) > 0).all(), "mixed tet orientation"
    tri2, _ = G.surface(V, T)                                                                          # faces of exactly one tet, oriented outward
    key = {tuple(sorted(t)) for t in tri.tolist()}; outer = np.array([tuple(sorted(t)) in key for t in tri2.tolist()])
    assert outer.sum() >= 0.99 * len(tri), f"outer surface: {outer.sum()} of {len(tri)} faces found among the tet boundary faces"
    print(f"outer surface: {outer.sum()} of {len(tri)} listed faces are one-tet faces (used); {int((~outer).sum())} other one-tet faces left out", flush=True)
    tri2 = tri2[outer]                                                                                 # g5 also has internal non-conforming faces (two-sided sheets): left out
    return dict(X0=V, T=T, tri=tri2, surf=np.unique(tri2), ilow=int(np.argmin(V[:, 2])), L=float(np.ptp(V, 0).max()), n=0, n_inner_faces=int((~outer).sum()))


def real_pokes(take=TAKE):
    s = PUB["setup"][str(take)]; tr = np.load(s["traj"]); tips, axes = tr["tips"].astype(float), tr["axes"].astype(float); out = []
    for a, b in s["runs"]:
        b = min(b, len(tips) - 1); out.append(dict(tips=tips[a:b + 1], axes=axes[a:b + 1], c=tips[b], frames=(a, b)))
    return out, s


def real_cfg(mesh, setup, E, nu=0.1, kA=None, seg=600):
    V, T = mesh["X0"], mesh["T"]; Xt = V[T]; vol = np.abs(np.linalg.det(np.transpose(Xt[:, 1:] - Xt[:, :1], (0, 2, 1)))) / 6.0; rho = M / vol.sum()
    fa = [0.5 * np.linalg.norm(np.cross(Xt[:, b] - Xt[:, a], Xt[:, c] - Xt[:, a]), axis=1) for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))]
    alt = 3.0 * vol / np.max(fa, axis=0); mu = E / (2 * (1 + nu)); kA = float(S5.R4.KA) if kA is None else kA
    mu_hi, nu_hi = 1.8 * mu, 0.35; cp = np.sqrt((2 * mu_hi * nu_hi / (1 - 2 * nu_hi) + 2 * mu_hi) / rho); dt_m = 0.3 * alt.min() / cp
    m = np.zeros(len(V)); np.add.at(m, T.ravel(), np.repeat(rho * vol / 4, 4)); A = np.zeros(len(V)); tri = mesh["tri"]
    np.add.at(A, tri.ravel(), np.repeat(G.tri_area(V, tri) / 3, 3)); dt_c = 0.6 / np.sqrt(kA * (A / m).max())
    L = float(np.ptp(V, 0).mean()); w1 = np.pi * np.sqrt(E / rho) / L; eta_z = 0.6 * E / w1                                 # damping ratio 0.3 on the lowest mode ...
    eta = min(eta_z, 0.25 * rho * alt.min() ** 2 / min(dt_m, dt_c)); zeta1 = 0.3 * eta / eta_z                             # ... capped so the viscous limit does not set the step
    dt_v = 0.25 * rho * alt.min() ** 2 / eta
    fps = 30.0; dt = min(dt_m, dt_c, dt_v); sub = int(np.ceil(1.0 / fps / dt)); dt = 1.0 / fps / sub
    Rs = np.asarray(setup["R"], float); ts = np.asarray(setup["t"], float); tp = ts + np.array([0.0, 0.0, float(setup["zf"]) - float((V @ Rs.T + ts)[:, 2].min())])   # pose of the true mesh, kept for every geometry
    return dict(M=M, zf=float(setup["zf"]), gap=0.0, tp=tp.tolist(), g=9.81, kA=kA, mu_f=0.3, rad=0.010, len=0.19, mu_s=0.5, mu_sd=0.0, eps_v=float(opt.get('eps_v', 1e-3)), re=float(opt.get('re', 3e-3)), fps=fps, dt=dt, sub=sub, settle=0.2, settle_damp=30.0,
                poke_damp=0.0, eta=float(eta), chunk=600, seg=seg, E=E, nu=nu, mu=mu, rho=rho, R0=np.asarray(setup["R"], float).tolist(), t0=np.asarray(setup["t"], float).tolist(),
                device=DEV, zeta1=float(zeta1), dt_parts=dict(material=dt_m, contact=dt_c, viscous=dt_v))


def say_to(f):
    def say(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); f.write(s + "\n"); f.flush()
    return say


def calibrate_E(mesh, pokes, setup, take, say, E0=2.0e4):
    """Neo-Hookean modulus whose peak force on the first fitted poke matches the observed peak of the real take (force is close to linear in E)."""
    Fobs = np.load(HOME + "/vbd0/scenarios/obs.npz")[f"F{take}c"]; a, b = pokes[0]["frames"]; pk_obs = float(Fobs[a:b + 1].max())
    cfg = real_cfg(mesh, setup, E0); sim = S.Sim(mesh, cfg); t0 = time.time(); fw = sim.forward(mesh["X0"], [np.log(cfg["mu"]), cfg["nu"]], pokes[:1]); pk = float(fw["F"][0].max())
    E = E0 * pk_obs / max(pk, 1e-6); say(f"calibration: E0 {E0:.0f} Pa gives peak {pk:.2f} N on poke 1 vs observed {pk_obs:.2f} N -> E {E:.0f} Pa ({time.time() - t0:.0f} s, one poke)")
    return E


def check():
    f = open(OUT + "/check.log", "w"); say = say_to(f); mesh = real_mesh(); pokes, setup = real_pokes(); say(f"g5 mesh: {len(mesh['X0'])} nodes, {len(mesh['T'])} tets, {len(np.unique(mesh['tri']))} surface nodes ({mesh['n_inner_faces']} internal one-tet faces left out); take {TAKE}: {len(pokes)} pokes, frames {[p['frames'] for p in pokes]}")
    E = calibrate_E(mesh, pokes, setup, TAKE, say); cfg = real_cfg(mesh, setup, E); t0 = time.time(); S.Sim(mesh, cfg).forward(mesh["X0"], [np.log(cfg["mu"]), cfg["nu"]], pokes[:1])
    say(f"forward of poke 1 ({len(pokes[0]['tips']) - 1} frames + settle) at the calibrated E: {time.time() - t0:.1f} s"); say(f"dt {cfg['dt']:.2e} s ({cfg['sub']} substeps per frame; limits {({k: f'{v:.1e}' for k, v in cfg['dt_parts'].items()})}), eta {cfg['eta']:.2f} Pa s (lowest-mode damping ratio {cfg['zeta1']:.3f}), kA {cfg['kA']:.2e}")
    par = G.Param(mesh["X0"], mesh["T"], mesh["tri"]); th_t = np.array([np.log(cfg["mu"]), cfg["nu"]]); pk = pokes[:1]; pk[0] = dict(pk[0], tips=pk[0]["tips"][:9], axes=pk[0]["axes"][:9])
    obs = Pb.synth(mesh, cfg, pk + pk + pk + pk, np.zeros(par.ns), th_t, npts=1500, n_free=3)
    old = Pb.FIT_POKES; Pb.FIT_POKES = (0,); prob = Pb.Problem(mesh, cfg, pk + pk + pk + pk, obs, SIG_F, SIG_PC, lam=1e6)
    th0 = th_t + np.array([np.log(1.2), 0.1]); Xs = par.X0[par.surf]; c = np.asarray(setup["R"]).T @ (pk[0]["tips"][-1] - np.asarray(setup["t"]))   # poke centre in the body frame (approx.)
    a0 = 3e-4 * np.exp(-((Xs - c) ** 2).sum(1) / (2 * 0.015 ** 2)); fw0 = prob.sim.forward(par.nodes(a0), th0, prob.fit); prob.update_cor(fw0)
    t0 = time.time(); o = prob.evaluate(th0, a0); tg = time.time() - t0; say(f"one evaluation (forward + adjoint, 8 frames of poke 1): {tg:.1f} s; L {o['L']:.2f} (force {o['LF']:.2f}, points {o['Lpc']:.2f})")
    rows = []
    for name, kind, dv, h in (("log mu", "t", np.array([1.0, 0.0]), 1e-4), ("nu", "t", np.array([0.0, 1.0]), 1e-4),
                              ("a: bump at poke 1", "a", np.exp(-((Xs - c) ** 2).sum(1) / (2 * 0.015 ** 2)), 1e-5),
                              ("a: random smooth", "a", np.linalg.solve(np.eye(par.ns) + 3.0 * par.Lap.toarray(), np.random.default_rng(3).normal(0, 1, par.ns)), 1e-5)):
        ad = float(o["gtheta"] @ dv) if kind == "t" else float(o["ga"] @ dv)
        ev = lambda sgn: (prob.evaluate(th0 + sgn * h * dv, a0, grad=False) if kind == "t" else prob.evaluate(th0, a0 + sgn * h * dv, grad=False))["L"]
        fd = (ev(1) - ev(-1)) / (2 * h); rows.append(dict(direction=name, ad=ad, fd=fd, ratio=ad / fd)); say(f"   {name:22s} AD {ad: .6e}  FD {fd: .6e}  ratio {ad / fd:.5f}")
    Pb.FIT_POKES = old; json.dump(dict(cfg={k: v for k, v in cfg.items() if k != "dt_parts"}, eval_s=tg, rows=rows), open(OUT + "/check.json", "w"), indent=1, default=float)


def align_pose(V, mesh, cfg, th, obs, say, outer=3, inner=12):
    """Rigid pose of the shape V from the point clouds of the frames without contact: ICP (closest points) of the simulated settled surface onto
    the clouds, body re-placed so that R0 X' + tp = Rw (R0 X + tp) + tw, re-settled; repeated `outer` times."""
    tri = mesh["tri"]; P = np.concatenate(obs["pc_free"]); R0 = np.asarray(cfg["R0"], float); tp = np.asarray(cfg["tp"], float); V = np.array(V, float)
    for it in range(outer):
        Y = S.Sim(dict(mesh, X0=V), cfg).forward(V, th, [])["xs_settle"]; Rw = np.eye(3); tw = np.zeros(3); cY = Y.mean(0)
        for k in range(inner):
            c = G.correspond(Y, tri, P); Q = (c["w"][:, :, None] * Y[tri[c["t"]]]).sum(1)
            if k == 0:
                d0 = float(np.sqrt(((Q - P) ** 2).sum(1).mean()))
            cq, cp = Q.mean(0), P.mean(0); U, _, Vt = np.linalg.svd((Q - cq).T @ (P - cp)); dd = np.sign(np.linalg.det(U @ Vt)); Ri = (U @ np.diag([1.0, 1.0, dd]) @ Vt).T
            ti = cp - Ri @ cq; Y = Y @ Ri.T + ti; Rw = Ri @ Rw; tw = Ri @ tw + ti
        c = G.correspond(Y, tri, P); Q = (c["w"][:, :, None] * Y[tri[c["t"]]]).sum(1); d1 = float(np.sqrt(((Q - P) ** 2).sum(1).mean()))
        ang = float(np.degrees(np.arccos(np.clip((np.trace(Rw) - 1) / 2, -1, 1))))
        say(f"   pose step {it + 1}: rotation {ang:.3f} deg, centroid shift {1e3 * np.linalg.norm(Rw @ cY + tw - cY):.3f} mm, cloud-to-surface rms {1e3 * d0:.3f} -> {1e3 * d1:.3f} mm")
        V = ((V @ R0.T + tp) @ Rw.T + tw - tp) @ R0
    return V


def kabsch(X, Y, idx):
    """X moved rigidly onto Y (least squares over the nodes idx)."""
    A, B = X[idx], Y[idx]; ca, cb = A.mean(0), B.mean(0); U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb)); d = np.sign(np.linalg.det(U @ Vt))
    R = (U @ np.diag([1.0, 1.0, d]) @ Vt).T; return (X - ca) @ R.T + cb


def run(sc):
    fit = tuple(int(i) - 1 for i in opt.get("fit", "1,2,3").split(",")); hold = int(opt.get("hold", "4")) - 1; rounds = int(opt.get("rounds", 3)); iters = int(opt.get("iters", 10))
    tag = f"{sc}_T{TAKE}" + opt.get("sfx", ""); f = open(f"{OUT}/{tag}.log", "w"); say = say_to(f); t_all = time.time(); mesh = real_mesh(); pokes, setup = real_pokes(); Pb.FIT_POKES = fit; Pb.HOLD_POKE = hold
    E = calibrate_E(mesh, [pokes[fit[0]]], setup, TAKE, say); cfg = real_cfg(mesh, setup, E); par = G.Param(mesh["X0"], mesh["T"], mesh["tri"]); th_t = np.array([np.log(cfg["mu"]), cfg["nu"]])
    say(f"options {opt}"); say(f"scenario {sc}, take {TAKE}: pokes fit {[p + 1 for p in fit]} hold {hold + 1}; dt {cfg['dt']:.2e} s x {cfg['sub']} per frame; truth E {E:.0f} Pa nu {cfg['nu']}")
    obs = Pb.synth(mesh, cfg, pokes, np.zeros(par.ns), th_t, npts=3000, n_free=10)                    # truth geometry = g5 (a = 0)
    if opt.get("cont", "0") != "1":
        obs["pc_cont"] = {p: {} for p in obs["pc_cont"]}; say("objective: force + point clouds of the frames without contact (contact-frame clouds left out; cont=1 includes them)")
    Vtrue = mesh["X0"]
    if sc == "C":
        Vstart = Vtrue.copy(); src = "truth"
    else:
        gfile = HOME + "/vbd0/out/g_A_default/shape.npy"; src = gfile if os.path.exists(gfile) else HOME + "/agent0/scenarios/A/mesh_init.npy"; Vstart = np.load(src).astype(float)
    mesh_s = dict(mesh, X0=Vstart); par = G.Param(Vstart, mesh["T"], mesh["tri"]); a0 = np.zeros(par.ns)                     # parameterisation around the start shape
    th0 = np.array([th_t[0] + np.log(1.35), 0.25]); say(f"start geometry: {src}; start material mu +35 %, nu 0.25")
    prev = opt.get("resume")
    if prev:
        z = np.load(f"{OUT}/{prev}.npz"); Vstart = z["Vstart"]; mesh_s = dict(mesh, X0=Vstart); par = G.Param(Vstart, mesh["T"], mesh["tri"])
        say(f"resumed from {prev}: start pose, point-cloud geometry, lambda and two-stage material reused")
    elif opt.get("pose", "1") == "1":
        say("rigid pose of the start shape from the clouds of the frames without contact (ICP)"); Vstart = align_pose(Vstart, mesh, cfg, th0, obs, say)
        mesh_s = dict(mesh, X0=Vstart); par = G.Param(Vstart, mesh["T"], mesh["tri"])
    near = np.zeros(par.ns, bool); Xs0 = Vstart[par.surf]; Rb = np.asarray(setup["R"]); tb = np.asarray(cfg["tp"])

    def surf_err(Xfit):
        """Signed distance of the true surface nodes to the fitted surface (body frame): rms, near the fitted pokes, max."""
        c = G.correspond(Xfit, mesh["tri"], Vtrue[par.surf]); e = G.pc_residual(Xfit, mesh["tri"], Vtrue[par.surf], c); return e

    sim_s = lambda: S.Sim(mesh_s, cfg)
    for i in fit:
        kpk = int(np.argmax(obs["F"][i])); cb = (pokes[i]["tips"][kpk] - tb) @ Rb; near |= np.linalg.norm(Xs0 - cb, axis=1) < 0.025

    def score(tg, th, a):
        X = par.nodes(a); fw = sim_s().forward(X, th, pokes); r = [fw["F"][p][1:] - obs["F"][p][1:] for p in range(len(pokes))]; e = surf_err(X); ea = surf_err(kabsch(X, Vtrue, par.surf))
        s = dict(tag=tg, mu_err_pct=100 * (np.exp(th[0] - th_t[0]) - 1), nu=float(th[1]), geo_rms_mm=1e3 * float(np.sqrt((e ** 2).mean())), geo_near_mm=1e3 * float(np.sqrt((e[near] ** 2).mean())),
                 geo_max_mm=1e3 * float(np.abs(e).max()), geo_rms_aligned_mm=1e3 * float(np.sqrt((ea ** 2).mean())), force_rms_fit=float(np.sqrt(np.mean(np.concatenate([r[i] for i in fit]) ** 2))), force_rms_hold=float(np.sqrt((r[hold] ** 2).mean())))
        say(f"[{tg}] mu {s['mu_err_pct']:+.2f} %, nu {s['nu']:.3f}; surface error rms {s['geo_rms_mm']:.3f} mm (near fitted pokes {s['geo_near_mm']:.3f}, max {s['geo_max_mm']:.3f}; after rigid alignment {s['geo_rms_aligned_mm']:.3f}); force rms fit {s['force_rms_fit']:.3f} N, held-out poke {s['force_rms_hold']:.3f} N ({s['force_rms_hold'] / SIG_F:.2f} x noise)")
        return s
    res = dict(scenario=sc, take=TAKE, fit=fit, hold=hold, E_true=E, start=src, scores=[]); res["scores"].append(score("start", th0, a0))
    prob = Pb.Problem(mesh_s, cfg, pokes, obs, SIG_F, SIG_PC, lam=1.0); prob.dyn_cor = opt.get("dyncor", "1") == "1"; say(f"closest-point correspondences every evaluation: {prob.dyn_cor}"); fw0 = prob.sim.forward(par.nodes(a0), th0, prob.fit); prob.update_cor(fw0)
    if prev:
        a_pc = z["a_pc"]; th2 = z["th2"]; prob.lam = json.load(open(f"{OUT}/{prev}.json"))["lam"]; res["lam"] = prob.lam; res["resumed_from"] = prev
        say(f"two-stage material reused: mu {100 * (np.exp(th2[0] - th_t[0]) - 1):+.2f} %, nu {th2[1]:.3f}; lambda {prob.lam:.0e}"); res["scores"].append(score("two-stage", th2, a_pc))
    else:
        say("(0) point-cloud-only geometry (frames without contact), lambda by cross-validation"); pc = Pb.pc_only(prob, fw0, [1e5, 1e6, 1e7, 1e8], say=say); a_pc = pc["a"]; prob.lam = pc["lam"]
        res["lam"] = pc["lam"]; res["scores"].append(score("point cloud only", th0, a_pc))
        say("(1) two-stage: geometry fixed, material fitted"); prob.update_cor(prob.sim.forward(par.nodes(a_pc), th0, prob.fit)); th2, _ = Pb.material_only(prob, th0, a_pc, iters=iters, say=say)
        res["scores"].append(score("two-stage", th2, a_pc))
    warm = opt.get("warm", "1") == "1"; say(f"(2) joint: material + every surface node, adjoint gradient, whitened L-BFGS; start material: {'two-stage result' if warm else 'start'}"); t0 = time.time(); prob.nev = 0; prob.t_ev = 0.0
    thj, aj = prob.solve(th2 if warm else th0, a_pc, rounds=rounds, iters=iters, say=say); res["joint_s"] = time.time() - t0; res["joint_evals"] = prob.nev; res["scores"].append(score("joint", thj, aj)); res["rounds"] = prob.log
    np.savez(f"{OUT}/{tag}.npz", a_pc=a_pc, a_joint=aj, th_true=th_t, th0=th0, th2=th2, thj=thj, Vstart=Vstart, **{f"F_obs_{p + 1}": q for p, q in enumerate(obs["F"])}); res["wall_s"] = time.time() - t_all
    json.dump(res, open(f"{OUT}/{tag}.json", "w"), indent=1, default=float); say(f"done in {res['wall_s'] / 60:.1f} min")


if __name__ == "__main__":
    import warp as wp
    wp.config.quiet = True
    check() if sys.argv[1] == "check" else run(sys.argv[2])
