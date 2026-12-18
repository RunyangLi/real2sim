"""ad0 checks. (1) checkpointed backward == one tape over the whole run (random seeds). (2) gradient of the full objective (force + point cloud +
regulariser, frozen correspondences, through the parameterisation a -> X) == central finite differences along material and geometry directions."""
import sys, time, json
import numpy as np
import ad_problem as Pb
import ad_geom as G

n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
mesh = Pb.make_mesh(n); cfg = Pb.make_cfg(mesh); cfg.update(settle=0.02, chunk=60, seg=97); pokes = Pb.make_pokes(mesh, cfg, nf=8)
print(f"mesh n={n}: {len(mesh['X0'])} nodes, {len(mesh['T'])} tets, dt {cfg['dt']:.2e} s, {cfg['sub']} substeps per frame")
par = G.Param(mesh["X0"], mesh["T"], mesh["tri"]); th_t = np.array([np.log(cfg["mu"]), cfg["nu"]]); a_t = Pb.true_a(mesh, par)
sim = Pb.S.Sim(mesh, cfg); rng = np.random.default_rng(5)

# (1) checkpointed vs full tape, two pokes, random seeds
pk = pokes[:2]; X = par.nodes(0.5 * a_t); th = th_t + np.array([0.2, 0.1]); fw = sim.forward(X, th, pk)
sF = [rng.normal(0, 1, q.shape) for q in fw["F"]]; sx = [rng.normal(0, 1, q.shape) for q in fw["xs"]]; ss = rng.normal(0, 1, fw["xs_settle"].shape)
t0 = time.time(); b1 = sim.backward(fw, pk, sF, sx, ss); t1 = time.time(); b2 = sim.full_tape_grad(X, th, pk, sF, sx, ss); t2 = time.time()
rel = lambda u, v: float(np.linalg.norm(u - v) / np.linalg.norm(v))
print(f"(1) checkpointed vs full tape: rel. difference gX {rel(b1['gX'], b2['gX']):.2e}, gtheta {rel(b1['gtheta'], b2['gtheta']):.2e}  ({t1 - t0:.1f} s vs {t2 - t1:.1f} s)")

# (2) full objective vs finite differences
obs = Pb.synth(mesh, cfg, pokes, a_t, th_t, npts=600, n_free=3)
prob = Pb.Problem(mesh, cfg, pokes, obs, 0.122, 0.0025, lam=1e6)
th0 = th_t + np.array([np.log(1.35), 0.15]); a0 = np.zeros(par.ns); fw0 = prob.sim.forward(par.nodes(a0), th0, prob.fit); prob.update_cor(fw0)
o = prob.evaluate(th0, a0); print(f"(2) objective at the start: L {o['L']:.2f} (force {o['LF']:.2f}, points {o['Lpc']:.2f}, reg {o['Lreg']:.2f}), force rms {o['frms']:.3f} N")
Xs = par.X0[par.surf]; L = mesh["L"]; top = np.abs(Xs[:, 2] - L) < 1e-9
dirs = {"log mu": ("t", np.array([1.0, 0.0]), 1e-4), "nu": ("t", np.array([0.0, 1.0]), 1e-4),
        "a: bump under poke 1": ("a", np.exp(-((Xs - [0.5 * L, 0.5 * L, L]) ** 2).sum(1) / (2 * 0.015 ** 2)) * top, 1e-5),
        "a: bump on the side face": ("a", np.exp(-((Xs - [L, 0.5 * L, 0.5 * L]) ** 2).sum(1) / (2 * 0.02 ** 2)) * (np.abs(Xs[:, 0] - L) < 1e-9), 1e-5),
        "a: random smooth field": ("a", np.linalg.solve(np.eye(par.ns) + 3.0 * par.Lap.toarray(), rng.normal(0, 1, par.ns)), 1e-5)}
rows = []
for name, (kind, dvec, h) in dirs.items():
    ad = float(o["gtheta"] @ dvec) if kind == "t" else float(o["ga"] @ dvec)
    Lp = prob.evaluate(th0 + h * dvec, a0, grad=False)["L"] if kind == "t" else prob.evaluate(th0, a0 + h * dvec, grad=False)["L"]
    Lm = prob.evaluate(th0 - h * dvec, a0, grad=False)["L"] if kind == "t" else prob.evaluate(th0, a0 - h * dvec, grad=False)["L"]
    fd = (Lp - Lm) / (2 * h); rows.append(dict(direction=name, ad=ad, fd=fd, ratio=ad / fd)); print(f"    {name:28s} AD {ad: .6e}  FD {fd: .6e}  ratio {ad / fd:.5f}")
json.dump(dict(n=n, ckpt_vs_full=dict(gX=rel(b1['gX'], b2['gX']), gtheta=rel(b1['gtheta'], b2['gtheta'])), fd=rows), open(f"check_grad_n{n}.json", "w"), indent=1)
