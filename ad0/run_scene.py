"""ad0 run: python run_scene.py A|C [n]. Scenario A: flat start geometry (truth has four bumps), material off (+35 % mu, nu 0.25 vs 0.10).
Scenario C: start geometry = truth, same material start. Steps: (0) point-cloud-only geometry with lambda by cross-validation (the role of G);
(1) two-stage baseline: that geometry fixed, material fitted; (2) joint fit of material and every surface node by the adjoint, from the same start.
Scores against the truth and on the held-out poke (poke 4, never used in fitting)."""
import sys, json, time
import numpy as np
import ad_problem as Pb, ad_geom as G

sc = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 8; t_all = time.time(); logf = open(f"run_{sc}.log", "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()

mesh = Pb.make_mesh(n); cfg = Pb.make_cfg(mesh); pokes = Pb.make_pokes(mesh, cfg); par = G.Param(mesh["X0"], mesh["T"], mesh["tri"])
th_t = np.array([np.log(cfg["mu"]), cfg["nu"]]); a_t = Pb.true_a(mesh, par); obs = Pb.synth(mesh, cfg, pokes, a_t, th_t)
th0 = np.array([th_t[0] + np.log(1.35), 0.25]); a0 = np.zeros(par.ns) if sc == "A" else a_t.copy()
say(f"scenario {sc}: mesh {len(mesh['X0'])} nodes / {len(mesh['T'])} tets / {par.ns} surface nodes, dt {cfg['dt']:.2e} s x {cfg['sub']} per frame, 4 pokes x 15 frames (pokes 1-3 fit, 4 held out)")
say(f"truth: mu {cfg['mu']:.0f} Pa, nu {cfg['nu']}, bumps up to {1e3 * np.abs(a_t).max():.2f} mm; start: mu {np.exp(th0[0]):.0f} Pa, nu {th0[1]}, geometry {'flat' if sc == 'A' else 'truth'}")
Xs0 = par.X0[par.surf]; L = mesh["L"]; near = np.zeros(par.ns, bool)
for i in Pb.FIT_POKES:
    near |= (np.abs(Xs0[:, 2] - L) < 1e-9) & (np.linalg.norm(Xs0[:, :2] - np.array(pokes[i]["c"]), axis=1) < 0.025)
hold = (np.abs(Xs0[:, 2] - L) < 1e-9) & (np.linalg.norm(Xs0[:, :2] - np.array(pokes[Pb.HOLD_POKE]["c"]), axis=1) < 0.025)


def score(tag, th, a):
    X = par.nodes(a); fw = Pb.S.Sim(mesh, cfg).forward(X, th, pokes); FF = np.array(fw["F"]); r = FF[:, 1:] - np.array(obs["F"])[:, 1:]; rc = FF[:, 1:] - np.array(obs["F_clean"])[:, 1:]; e = a - a_t
    s = dict(tag=tag, mu_err_pct=100 * (np.exp(th[0] - th_t[0]) - 1), nu=float(th[1]), nu_err=float(th[1] - th_t[1]), geo_rms_mm=1e3 * float(np.sqrt((e ** 2).mean())),
             geo_near_pokes_rms_mm=1e3 * float(np.sqrt((e[near] ** 2).mean())), geo_max_mm=1e3 * float(np.abs(e).max()),
             force_rms_fit_N=float(np.sqrt((r[list(Pb.FIT_POKES)] ** 2).mean())), force_rms_hold_N=float(np.sqrt((r[Pb.HOLD_POKE] ** 2).mean())),
             hold_vs_clean_N=float(np.sqrt((rc[Pb.HOLD_POKE] ** 2).mean())), hold_ratio_to_noise=float(np.sqrt((r[Pb.HOLD_POKE] ** 2).mean())) / 0.122)
    say(f"[{tag}] mu {s['mu_err_pct']:+.2f} %, nu {s['nu']:.3f} ({s['nu_err']:+.3f}); geometry rms {s['geo_rms_mm']:.3f} mm (near fitted pokes {s['geo_near_pokes_rms_mm']:.3f}, max {s['geo_max_mm']:.3f}); "
        f"force rms fit {s['force_rms_fit_N']:.3f} N, held-out poke {s['force_rms_hold_N']:.3f} N = {s['hold_ratio_to_noise']:.2f} x noise (vs clean truth {s['hold_vs_clean_N']:.3f} N)")
    return s, fw


res = dict(scenario=sc, n=n, cfg={k: (float(v) if np.isscalar(v) else v) for k, v in cfg.items()}, truth=dict(mu=cfg["mu"], nu=cfg["nu"]), scores=[])
res["scores"].append(score("start", th0, a0)[0]); res["scores"].append(score("truth (reference)", th_t, a_t)[0])
prob = Pb.Problem(mesh, cfg, pokes, obs, 0.122, 0.0025, lam=1.0)
fw0 = prob.sim.forward(par.nodes(a0), th0, prob.fit); prob.update_cor(fw0)
say("(0) point-cloud-only geometry, lambda by 5-fold cross-validation over frames")
pc = Pb.pc_only(prob, fw0, [1e4, 1e5, 1e6, 1e7, 1e8], say=say); a_pc = a0 + pc["a"]; prob.lam = pc["lam"]; say(f"   chosen lambda {pc['lam']:.1e}")
res["lambda_cv"] = pc["table"]; res["lam"] = pc["lam"]; res["scores"].append(score("point cloud only (G), start material", th0, a_pc)[0])
say("(1) two-stage baseline: geometry fixed at the point-cloud result, material fitted")
prob.update_cor(prob.sim.forward(par.nodes(a_pc), th0, prob.fit)); th_2s, h2 = Pb.material_only(prob, th0, a_pc, say=say); res["scores"].append(score("two-stage (G then M)", th_2s, a_pc)[0])
say("(2) joint fit (material + every surface node, adjoint gradient, whitened L-BFGS), from the point-cloud geometry and the start material")
t0 = time.time(); prob.nev = 0; prob.t_ev = 0.0; th_j, a_j = prob.solve(th0, a_pc, rounds=6, iters=12, say=say); res["joint_wall_s"] = time.time() - t0; res["joint_evals"] = prob.nev
s_j, fw_j = score("joint", th_j, a_j); res["scores"].append(s_j); res["rounds"] = prob.log
np.savez(f"run_{sc}.npz", a_true=a_t, a0=a0, a_pc=a_pc, a_joint=a_j, th_true=th_t, th0=th0, th_2s=th_2s, th_joint=th_j, surf_xyz=Xs0, F_obs=np.array(obs["F"]), F_clean=np.array(obs["F_clean"]), F_joint=np.array(fw_j["F"]))
res["wall_s"] = time.time() - t_all; json.dump(res, open(f"run_{sc}.json", "w"), indent=1, default=float); say(f"done in {res['wall_s'] / 60:.1f} min")
