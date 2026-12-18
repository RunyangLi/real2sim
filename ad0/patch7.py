"""patch 7: pokes of different lengths (take 1: 24, 26, 28, 26 frames). Sim.forward returns F and xs as per-poke lists; consumers index per poke."""
import os
def sub(fn, old, new, n=1):
    s = open(fn).read(); assert s.count(old) == n, (fn, old[:60], s.count(old)); open(fn, "w").write(s.replace(old, new))

sub("ad_sim.py", """out["F"] = np.array(out["F"]); out["xs"] = np.array(out["xs"]); out["theta"]""", """out["theta"]""")
sub("ad_problem.py", """        r = fw["F"][:, 1:] - self.obs["F"][list(FIT_POKES), 1:]; LF = 0.5 * float((r ** 2).sum()) / self.sig_F ** 2; sF = np.zeros_like(fw["F"]); sF[:, 1:] = r / self.sig_F ** 2
        Lpc = 0.0; s_set = np.zeros((nn, 3)); s_xs = np.zeros((len(FIT_POKES), fw["xs"].shape[1], nn, 3))""",
"""        r = [fw["F"][j][1:] - self.obs["F"][p][1:] for j, p in enumerate(FIT_POKES)]; LF = 0.5 * sum(float((q ** 2).sum()) for q in r) / self.sig_F ** 2
        sF = [np.r_[0.0, q / self.sig_F ** 2] for q in r]; r = np.concatenate(r)
        Lpc = 0.0; s_set = np.zeros((nn, 3)); s_xs = [np.zeros((len(x), nn, 3)) for x in fw["xs"]]""")
sub("ad_problem.py", "            s_xs[j, k] += G.pc_seed(nn, tri, c, e, self.sig_pc)", "            s_xs[j][k] += G.pc_seed(nn, tri, c, e, self.sig_pc)")
sub("ad_problem.py", """Fc = fw["F"].copy(); F = Fc + rng.normal(0, sig_F, Fc.shape); F[:, 0] = 0.0 + rng.normal(0, sig_F, len(F))""",
    """Fc = [f.copy() for f in fw["F"]]; F = [f + rng.normal(0, sig_F, f.shape) for f in Fc]""")
sub("ad_real.py", """r = fw["F"][:, 1:] - obs["F"][:, 1:]; e = surf_err(X)""", """r = [fw["F"][p][1:] - obs["F"][p][1:] for p in range(len(pokes))]; e = surf_err(X)""")
sub("ad_real.py", """force_rms_fit=float(np.sqrt((r[list(fit)] ** 2).mean())), force_rms_hold=float(np.sqrt((r[hold] ** 2).mean())))""",
    """force_rms_fit=float(np.sqrt(np.mean(np.concatenate([r[i] for i in fit]) ** 2))), force_rms_hold=float(np.sqrt((r[hold] ** 2).mean())))""")
sub("ad_real.py", """Vstart=Vstart, F_obs=obs["F"]); res""", """Vstart=Vstart, **{f"F_obs_{p + 1}": q for p, q in enumerate(obs["F"])}); res""")
if os.path.exists("run_scene.py"):
    sub("run_scene.py", """r = fw["F"][:, 1:] - obs["F"][:, 1:]; rc = fw["F"][:, 1:] - obs["F_clean"][:, 1:]""",
        """FF = np.array(fw["F"]); r = FF[:, 1:] - np.array(obs["F"])[:, 1:]; rc = FF[:, 1:] - np.array(obs["F_clean"])[:, 1:]""")
    sub("run_scene.py", """F_obs=obs["F"], F_clean=obs["F_clean"], F_joint=fw_j["F"])""", """F_obs=np.array(obs["F"]), F_clean=np.array(obs["F_clean"]), F_joint=np.array(fw_j["F"]))""")
if os.path.exists("check_grad.py"):
    sub("check_grad.py", """sF = rng.normal(0, 1, fw["F"].shape); sx = rng.normal(0, 1, fw["xs"].shape)""", """sF = [rng.normal(0, 1, q.shape) for q in fw["F"]]; sx = [rng.normal(0, 1, q.shape) for q in fw["xs"]]""")
if os.path.exists("diag2.py"):
    sub("diag2.py", """    r = fw["F"][:, 1:] - obs["F"][[0], 1:]; LF = 0.5 * float((r ** 2).sum()) / prob.sig_F ** 2; sF = np.zeros_like(fw["F"]); sF[:, 1:] = r / prob.sig_F ** 2
    Lpc = 0.0; s_set = np.zeros((nn, 3)); s_xs = np.zeros((1, fw["xs"].shape[1], nn, 3))""",
        """    r = fw["F"][0][1:] - obs["F"][0][1:]; LF = 0.5 * float((r ** 2).sum()) / prob.sig_F ** 2; sF = [np.r_[0.0, r / prob.sig_F ** 2]]
    Lpc = 0.0; s_set = np.zeros((nn, 3)); s_xs = [np.zeros((len(fw["xs"][0]), nn, 3))]""")
    sub("diag2.py", "s_xs[0, k] += G.pc_seed", "s_xs[0][k] += G.pc_seed")
    sub("diag2.py", "gF = prob.sim.backward(fw, prob.fit, sF, 0 * s_xs, 0 * s_set); gP = prob.sim.backward(fw, prob.fit, 0 * sF, s_xs, s_set)",
        "gF = prob.sim.backward(fw, prob.fit, sF, [0 * q for q in s_xs], 0 * s_set); gP = prob.sim.backward(fw, prob.fit, [0 * q for q in sF], s_xs, s_set)")
print("patch7 applied")
