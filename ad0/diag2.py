"""Why AD and FD disagree on the real mesh: gradient split into the force and the point-cloud parts, FD at three step sizes, repeat-evaluation noise.
Same set-up as `ad_real.py check` (8 frames of poke 1, take 1). -> out/diag2.log / .json"""
import os, sys, time, json
import numpy as np
sys.path[:0] = [os.path.expanduser("~/r2s_pokeflex/ad0")]
import ad_real as AR
import warp as wp
wp.config.quiet = True
G, S, Pb = AR.G, AR.S, AR.Pb
tag = sys.argv[1] if len(sys.argv) > 1 else "diag2"; over = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
f = open(f"{AR.OUT}/{tag}.log", "w"); say = AR.say_to(f)
mesh = AR.real_mesh(); pokes, setup = AR.real_pokes(); E = json.load(open(AR.OUT + "/check.json"))["cfg"]["E"]; cfg = AR.real_cfg(mesh, setup, E)
for k, v in over.items():
    cfg[k] = float(v)
say(f"E {E:.0f} Pa, overrides {over}, dt {cfg['dt']:.2e} x {cfg['sub']}, eta {cfg['eta']:.2f}")
par = G.Param(mesh["X0"], mesh["T"], mesh["tri"]); th_t = np.array([np.log(cfg["mu"]), cfg["nu"]]); pk = pokes[:1]; pk[0] = dict(pk[0], tips=pk[0]["tips"][:9], axes=pk[0]["axes"][:9])
obs = Pb.synth(mesh, cfg, pk + pk + pk + pk, np.zeros(par.ns), th_t, npts=1500, n_free=3)
Pb.FIT_POKES = (0,); prob = Pb.Problem(mesh, cfg, pk + pk + pk + pk, obs, AR.SIG_F, AR.SIG_PC, lam=1e6)
th0 = th_t + np.array([np.log(1.2), 0.1]); Xs = par.X0[par.surf]; c = np.asarray(setup["R"]).T @ (pk[0]["tips"][-1] - np.asarray(setup["t"]))
a0 = 3e-4 * np.exp(-((Xs - c) ** 2).sum(1) / (2 * 0.015 ** 2)); fw0 = prob.sim.forward(par.nodes(a0), th0, prob.fit); prob.update_cor(fw0)


def parts(th, a, grad):
    X = par.nodes(a); fw = prob.sim.forward(X, th, prob.fit); tri = mesh["tri"]; nn = len(X)
    r = fw["F"][0][1:] - obs["F"][0][1:]; LF = 0.5 * float((r ** 2).sum()) / prob.sig_F ** 2; sF = [np.r_[0.0, r / prob.sig_F ** 2]]
    Lpc = 0.0; s_set = np.zeros((nn, 3)); s_xs = [np.zeros((len(fw["xs"][0]), nn, 3))]
    for P, cc in zip(obs["pc_free"], prob.cor["free"]):
        e = G.pc_residual(fw["xs_settle"], tri, P, cc); Lpc += 0.5 * float(e @ e) / prob.sig_pc ** 2; s_set += G.pc_seed(nn, tri, cc, e, prob.sig_pc)
    for (p, k), cc in prob.cor["cont"].items():
        e = G.pc_residual(fw["xs"][0][k], tri, obs["pc_cont"][p][k], cc); Lpc += 0.5 * float(e @ e) / prob.sig_pc ** 2; s_xs[0][k] += G.pc_seed(nn, tri, cc, e, prob.sig_pc)
    out = dict(LF=LF, Lpc=Lpc, F=fw["F"][0].copy(), xset=fw["xs_settle"].copy())
    if grad:
        gF = prob.sim.backward(fw, prob.fit, sF, [0 * q for q in s_xs], 0 * s_set); gP = prob.sim.backward(fw, prob.fit, [0 * q for q in sF], s_xs, s_set)
        out.update(gF=(gF["gtheta"], par.grad_a(gF["gX"])), gP=(gP["gtheta"], par.grad_a(gP["gX"])))
    return out


t0 = time.time(); o = parts(th0, a0, True); say(f"forward + 2 adjoints: {time.time() - t0:.1f} s; LF {o['LF']:.3f}, Lpc {o['Lpc']:.3f}")
o2 = parts(th0, a0, False); say(f"repeat forward: dLF {o2['LF'] - o['LF']:.3e}, dLpc {o2['Lpc'] - o['Lpc']:.3e}, max |dF| {np.abs(o2['F'] - o['F']).max():.3e} N, max |dx settle| {np.abs(o2['xset'] - o['xset']).max():.3e} m")
dirs = [("log mu", "t", np.array([1.0, 0.0]), 1e-4), ("nu", "t", np.array([0.0, 1.0]), 1e-4),
        ("a: bump at poke 1", "a", np.exp(-((Xs - c) ** 2).sum(1) / (2 * 0.015 ** 2)), 1e-5),
        ("a: random smooth", "a", np.linalg.solve(np.eye(par.ns) + 3.0 * par.Lap.toarray(), np.random.default_rng(3).normal(0, 1, par.ns)), 1e-5)]
rows = []
for name, kind, dv, h0 in dirs:
    adF = float((o["gF"][0] if kind == "t" else o["gF"][1]) @ dv); adP = float((o["gP"][0] if kind == "t" else o["gP"][1]) @ dv); say(f"{name}: AD force {adF: .5e}, AD points {adP: .5e}")
    for h in (h0 / 10, h0, h0 * 10):
        pp = parts(th0 + h * dv, a0, False) if kind == "t" else parts(th0, a0 + h * dv, False); mm = parts(th0 - h * dv, a0, False) if kind == "t" else parts(th0, a0 - h * dv, False)
        fdF = (pp["LF"] - mm["LF"]) / (2 * h); fdP = (pp["Lpc"] - mm["Lpc"]) / (2 * h); rows.append(dict(direction=name, h=h, adF=adF, fdF=fdF, adP=adP, fdP=fdP))
        say(f"   h {h:.0e}: FD force {fdF: .5e} (ratio {adF / fdF:.4f}), FD points {fdP: .5e} (ratio {adP / fdP:.4f})")
json.dump(dict(cfg={k: v for k, v in cfg.items() if k != "dt_parts"}, rows=rows), open(f"{AR.OUT}/{tag}.json", "w"), indent=1, default=float)
