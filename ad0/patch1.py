"""patch 1: outer surface from the mesh's own tri (oriented by the tets), viscosity capped at the material/contact step, ping-pong buffers in the tape-free forward."""
import re
def sub(fn, old, new):
    s = open(fn).read(); assert s.count(old) == 1, (fn, old[:60], s.count(old)); open(fn, "w").write(s.replace(old, new))

sub("ad_real.py", """    tri2, surf = G.surface(V, T)                                                                       # outward triangles from the tets (same surface as tri)
    return dict(X0=V, T=T, tri=tri2, surf=surf, ilow=int(np.argmin(V[:, 2])), L=float(np.ptp(V, 0).max()), n=0)""",
"""    tri2, _ = G.surface(V, T)                                                                          # faces of exactly one tet, oriented outward
    key = {tuple(sorted(t)) for t in tri.tolist()}; outer = np.array([tuple(sorted(t)) in key for t in tri2.tolist()])
    assert outer.sum() == len(tri), f"outer surface: {outer.sum()} of {len(tri)} faces found among the tet boundary faces"
    tri2 = tri2[outer]                                                                                 # g5 also has internal non-conforming faces (two-sided sheets): left out
    return dict(X0=V, T=T, tri=tri2, surf=np.unique(tri2), ilow=int(np.argmin(V[:, 2])), L=float(np.ptp(V, 0).max()), n=0, n_inner_faces=int((~outer).sum()))""")

sub("ad_real.py", """    L = float(np.ptp(V, 0).mean()); w1 = np.pi * np.sqrt(E / rho) / L; eta = 0.6 * E / w1                                   # damping ratio ~0.3 on the lowest mode
    dt_v = 0.25 * rho * alt.min() ** 2 / eta
    m = np.zeros(len(V)); np.add.at(m, T.ravel(), np.repeat(rho * vol / 4, 4)); A = np.zeros(len(V)); tri = mesh["tri"]
    np.add.at(A, tri.ravel(), np.repeat(G.tri_area(V, tri) / 3, 3)); dt_c = 0.6 / np.sqrt(kA * (A / m).max())""",
"""    m = np.zeros(len(V)); np.add.at(m, T.ravel(), np.repeat(rho * vol / 4, 4)); A = np.zeros(len(V)); tri = mesh["tri"]
    np.add.at(A, tri.ravel(), np.repeat(G.tri_area(V, tri) / 3, 3)); dt_c = 0.6 / np.sqrt(kA * (A / m).max())
    L = float(np.ptp(V, 0).mean()); w1 = np.pi * np.sqrt(E / rho) / L; eta_z = 0.6 * E / w1                                 # damping ratio 0.3 on the lowest mode ...
    eta = min(eta_z, 0.25 * rho * alt.min() ** 2 / min(dt_m, dt_c)); zeta1 = 0.3 * eta / eta_z                             # ... capped so the viscous limit does not set the step
    dt_v = 0.25 * rho * alt.min() ** 2 / eta""")

sub("ad_real.py", """                device=DEV, dt_parts=dict(material=dt_m, contact=dt_c, viscous=dt_v))""",
"""                device=DEV, zeta1=float(zeta1), dt_parts=dict(material=dt_m, contact=dt_c, viscous=dt_v))""")

sub("ad_real.py", """eta {cfg['eta']:.2f} Pa s, kA""", """eta {cfg['eta']:.2f} Pa s (lowest-mode damping ratio {cfg['zeta1']:.3f}), kA""")
sub("ad_real.py", """say(f"g5 mesh: {len(mesh['X0'])} nodes, {len(mesh['T'])} tets, {len(np.unique(mesh['tri']))} surface nodes;""",
    """say(f"g5 mesh: {len(mesh['X0'])} nodes, {len(mesh['T'])} tets, {len(np.unique(mesh['tri']))} surface nodes ({mesh['n_inner_faces']} internal one-tet faces left out);""")
sub("ad_real.py", """    E = calibrate_E(mesh, pokes, setup, TAKE, say); cfg = real_cfg(mesh, setup, E); say(""",
    """    E = calibrate_E(mesh, pokes, setup, TAKE, say); cfg = real_cfg(mesh, setup, E); t0 = time.time(); S.Sim(mesh, cfg).forward(mesh["X0"], [np.log(cfg["mu"]), cfg["nu"]], pokes[:1])
    say(f"forward of poke 1 ({len(pokes[0]['tips']) - 1} frames + settle) at the calibrated E: {time.time() - t0:.1f} s"); say(""")

sub("ad_sim.py", """    def substep(self, R, x, v, tip, ax, vs, damp, Fz, rg):
        d, c = self.d, self.c
        f = wp.zeros(self.nn, dtype=V3, device=d, requires_grad=rg); x1 = wp.zeros(self.nn, dtype=V3, device=d, requires_grad=rg); v1 = wp.zeros(self.nn, dtype=V3, device=d, requires_grad=rg)""",
"""    def substep(self, R, x, v, tip, ax, vs, damp, Fz, rg, out=None):
        d, c = self.d, self.c
        if out is None:                                                                          # taped: fresh buffers (the tape keeps every state)
            f = wp.zeros(self.nn, dtype=V3, device=d, requires_grad=rg); x1 = wp.zeros(self.nn, dtype=V3, device=d, requires_grad=rg); v1 = wp.zeros(self.nn, dtype=V3, device=d, requires_grad=rg)
        else:                                                                                    # tape-free: reused buffers
            f, x1, v1 = out; f.zero_()""")

sub("ad_sim.py", """        \"\"\"plan: list of (tip, ax, vs, damp) per substep.\"\"\"
        for tip, ax, vs, damp in plan:
            x, v = self.substep(R, x, v, tip, ax, vs, damp, Fz, rg)
        return x, v""",
"""        \"\"\"plan: list of (tip, ax, vs, damp) per substep.\"\"\"
        if rg:
            for tip, ax, vs, damp in plan:
                x, v = self.substep(R, x, v, tip, ax, vs, damp, Fz, rg)
            return x, v
        if not hasattr(self, "_pp"):
            self._pp = [[wp.zeros(self.nn, dtype=V3, device=self.d) for _ in range(3)] for _ in range(2)]
        for tip, ax, vs, damp in plan:
            b = self._pp[1] if (x.ptr == self._pp[0][1].ptr or v.ptr == self._pp[0][2].ptr) else self._pp[0]
            x, v = self.substep(R, x, v, tip, ax, vs, damp, Fz, False, out=b)
        return x, v""")
print("patch1 applied")
