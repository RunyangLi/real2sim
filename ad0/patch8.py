"""patch 8: (1) closest-point correspondences recomputed at every evaluation (prob.dyn_cor; on for the real runs): with correspondences frozen
at the start state the point term (10x the force term) anchored the material near its start (two-stage C left nu at 0.252 although the
force misfit is dominated by nu); (2) one log line per evaluation; (3) geometry error also after a rigid (Kabsch) alignment, since the
point clouds fix the settled world shape and settling on the floor can shift/tilt the body."""
def sub(fn, old, new, n=1):
    s = open(fn).read(); assert s.count(old) == n, (fn, old[:60], s.count(old)); open(fn, "w").write(s.replace(old, new))

sub("ad_problem.py", "self.cor = None; self.nev = 0;", "self.cor = None; self.dyn_cor = False; self.nev = 0;")
sub("ad_problem.py", """        fw = self.sim.forward(X, theta, self.fit); tri = self.mesh["tri"]; nn = len(X); out = dict(fw=fw)
""", """        fw = self.sim.forward(X, theta, self.fit); tri = self.mesh["tri"]; nn = len(X); out = dict(fw=fw)
        if self.dyn_cor:
            self.update_cor(fw)                                                                            # closest-point correspondences at the current state
""")
sub("ad_problem.py", """theta=th.tolist(), y=np.array(y))); return o["L"], g""",
    """theta=th.tolist(), y=np.array(y)))
                say(f"      eval {len(hist)}: log mu {th[0]:.4f}, nu {th[1]:.4f}; L {o['L']:.1f} (force {o['LF']:.1f}, points {o['Lpc']:.1f}, reg {o['Lreg']:.1f}), force rms {o['frms']:.3f} N"); return o["L"], g""")
sub("ad_problem.py", """o = prob.evaluate(th, a); hist.append(dict(L=o["L"], frms=o["frms"], theta=th.tolist()))""",
    """o = prob.evaluate(th, a); hist.append(dict(L=o["L"], frms=o["frms"], theta=th.tolist()))
        say(f"      eval {len(hist)}: log mu {th[0]:.4f}, nu {th[1]:.4f}; L {o['L']:.1f} (force {o['LF']:.1f}, points {o['Lpc']:.1f}), force rms {o['frms']:.3f} N")""")
sub("ad_real.py", "def run(sc):", '''def kabsch(X, Y, idx):
    """X moved rigidly onto Y (least squares over the nodes idx)."""
    A, B = X[idx], Y[idx]; ca, cb = A.mean(0), B.mean(0); U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb)); d = np.sign(np.linalg.det(U @ Vt))
    R = (U @ np.diag([1.0, 1.0, d]) @ Vt).T; return (X - ca) @ R.T + cb


def run(sc):''')
sub("ad_real.py", """for p in range(len(pokes))]; e = surf_err(X)""", """for p in range(len(pokes))]; e = surf_err(X); ea = surf_err(kabsch(X, Vtrue, par.surf))""")
sub("ad_real.py", """geo_max_mm=1e3 * float(np.abs(e).max()), """, """geo_max_mm=1e3 * float(np.abs(e).max()), geo_rms_aligned_mm=1e3 * float(np.sqrt((ea ** 2).mean())), """)
sub("ad_real.py", """max {s['geo_max_mm']:.3f});""", """max {s['geo_max_mm']:.3f}; after rigid alignment {s['geo_rms_aligned_mm']:.3f});""")
sub("ad_real.py", """    prob = Pb.Problem(mesh_s, cfg, pokes, obs, SIG_F, SIG_PC, lam=1.0); fw0""",
    """    prob = Pb.Problem(mesh_s, cfg, pokes, obs, SIG_F, SIG_PC, lam=1.0); prob.dyn_cor = opt.get("dyncor", "1") == "1"; say(f"closest-point correspondences every evaluation: {prob.dyn_cor}"); fw0""")
print("patch8 applied")
