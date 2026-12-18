"""ad0 differentiable forward: explicit FEM, stable neo-Hookean (k_tets_v4 with mat = 0), float64, no mass scaling.
Node update = k_nodes_pv3 (penalty floor with Coulomb friction, cylindrical rod with flat end, end / side contact by the smaller penetration,
rod friction), without the statistics records, with an epsilon in the radial distance (sqrt(0) has an infinite adjoint).
The rest shape X enters through Dm^-1, the tet volumes, the node masses (density = M / volume) and the node contact areas, all computed inside a tape.

Gradients: forward once without a tape, keeping a checkpoint (x, v) at the start of every frame (pokes) and of every settle chunk;
backward replays each segment under its own tape, seeded at its end with the adjoint of the next segment plus the loss seeds of that frame.
Parameter adjoints (Dm^-1, volumes, masses, areas, log mu, nu) accumulate across all tapes and finally go through the rest tape to X."""
import numpy as np
import warp as wp

wp.config.quiet = True
f64 = wp.float64
V3 = wp.vec3d


@wp.kernel
def k_rest(X: wp.array(dtype=V3), tets: wp.array2d(dtype=wp.int32), Dmi: wp.array(dtype=wp.mat33d), vol: wp.array(dtype=f64), vsum: wp.array(dtype=f64)):
    e = wp.tid()
    i = tets[e, 0]; j = tets[e, 1]; k = tets[e, 2]; l = tets[e, 3]
    Dm = wp.matrix_from_cols(X[j] - X[i], X[k] - X[i], X[l] - X[i])
    v = wp.determinant(Dm) / f64(6.0)
    Dmi[e] = wp.inverse(Dm)
    vol[e] = v
    wp.atomic_add(vsum, 0, v)


@wp.kernel
def k_mass(tets: wp.array2d(dtype=wp.int32), vol: wp.array(dtype=f64), vsum: wp.array(dtype=f64), M: f64, m: wp.array(dtype=f64)):
    e = wp.tid()
    dm = f64(0.25) * M * vol[e] / vsum[0]
    wp.atomic_add(m, tets[e, 0], dm); wp.atomic_add(m, tets[e, 1], dm); wp.atomic_add(m, tets[e, 2], dm); wp.atomic_add(m, tets[e, 3], dm)


@wp.kernel
def k_area(X: wp.array(dtype=V3), tri: wp.array2d(dtype=wp.int32), area: wp.array(dtype=f64)):
    t = wp.tid()
    a = tri[t, 0]; b = tri[t, 1]; c = tri[t, 2]
    s = wp.length(wp.cross(X[b] - X[a], X[c] - X[a])) / f64(6.0)          # one third of the triangle area per node
    wp.atomic_add(area, a, s); wp.atomic_add(area, b, s); wp.atomic_add(area, c, s)


@wp.kernel
def k_place(X: wp.array(dtype=V3), Rp: wp.mat33d, tp: V3, x0: wp.array(dtype=V3)):
    """Start pose x0 = Rp X + tp with a constant pose (from the initial mesh: its lowest node gap above the table); the table contact during
    the settle decides where a changed bottom ends up."""
    i = wp.tid()
    x0[i] = Rp * X[i] + tp


@wp.kernel
def k_tets(x: wp.array(dtype=V3), v: wp.array(dtype=V3), tets: wp.array2d(dtype=wp.int32), Dmi: wp.array(dtype=wp.mat33d), vol: wp.array(dtype=f64),
           lmu: wp.array(dtype=f64), nu: wp.array(dtype=f64), eta: f64, f: wp.array(dtype=V3)):
    """Stable neo-Hookean as s5_var.k_tets_v4 (mat = 0): P = mu F + (lam + mu)(J - alpha) cof F, alpha = 1 + mu / (lam + mu);
    plus Kelvin-Voigt damping eta dF/dt (stands in for the foam's Prony / hysteresis dissipation; not identified)."""
    e = wp.tid()
    i = tets[e, 0]; j = tets[e, 1]; k = tets[e, 2]; l = tets[e, 3]
    mu = wp.exp(lmu[0]); n_ = nu[0]
    lam = f64(2.0) * mu * n_ / (f64(1.0) - f64(2.0) * n_)
    lnh = lam + mu
    alpha = f64(1.0) + mu / lnh
    x0 = x[i]
    F = wp.matrix_from_cols(x[j] - x0, x[k] - x0, x[l] - x0) * Dmi[e]
    c0 = V3(F[0, 0], F[1, 0], F[2, 0]); c1 = V3(F[0, 1], F[1, 1], F[2, 1]); c2 = V3(F[0, 2], F[1, 2], F[2, 2])
    C = wp.matrix_from_cols(wp.cross(c1, c2), wp.cross(c2, c0), wp.cross(c0, c1))
    J = wp.dot(c0, wp.cross(c1, c2))
    v0 = v[i]
    Fd = wp.matrix_from_cols(v[j] - v0, v[k] - v0, v[l] - v0) * Dmi[e]
    P = mu * F + (lnh * (J - alpha)) * C + eta * Fd
    H = (P * wp.transpose(Dmi[e])) * (-vol[e])
    h1 = V3(H[0, 0], H[1, 0], H[2, 0]); h2 = V3(H[0, 1], H[1, 1], H[2, 1]); h3 = V3(H[0, 2], H[1, 2], H[2, 2])
    wp.atomic_add(f, j, h1); wp.atomic_add(f, k, h2); wp.atomic_add(f, l, h3); wp.atomic_add(f, i, -(h1 + h2 + h3))


@wp.kernel
def k_nodes(x: wp.array(dtype=V3), v: wp.array(dtype=V3), f: wp.array(dtype=V3), m: wp.array(dtype=f64), area: wp.array(dtype=f64),
            dt: f64, g: V3, damp: f64, zf: f64, mu_f: f64, kA: f64, tip: V3, ax: V3, rad: f64, length: f64, vs: V3, mu_s: f64, mu_sd: f64, eps_v: f64, re: f64,
            x1: wp.array(dtype=V3), v1: wp.array(dtype=V3), Fz: wp.array(dtype=f64)):
    """k_nodes_pv3 without mass scaling, records and instances (rf = 0, zeta = 0); Coulomb friction regularised (smooth saturation). Fz accumulates the z force on the rod (sum over substeps)."""
    i = wp.tid()
    vi = v[i]; mi = m[i]; xi = x[i]
    a = f[i] / mi + g - damp * vi
    vn = vi + dt * a
    k2 = kA * area[i] / mi
    pen = zf - xi[2]
    if pen > f64(0.0):
        an = k2 * pen
        vn = vn + V3(f64(0.0), f64(0.0), dt * an)
        vt = V3(vn[0], vn[1], f64(0.0))
        s = wp.sqrt(wp.dot(vt, vt) + f64(1.0e-30))
        cap = mu_f * an * dt
        vn = vn - vt * (cap / wp.sqrt(s * s + cap * cap + eps_v * eps_v))              # smooth version of min(cap, s) / s (stick-slip kink removed)
    q = xi - tip
    h = wp.dot(q, ax)
    if h > f64(0.0) and h < length:
        rv = q - h * ax
        d = wp.sqrt(wp.dot(rv, rv) + f64(1.0e-16))
        if d < rad:
            qx = d - (rad - re)                                           # rounded cylinder: core radius rad - re, end plane at h = re, plus a ball of radius re
            qy = re - h
            rh = rv / d
            n = -ax
            pe = h
            if qx > f64(0.0) and qy > f64(0.0):                           # rim arc
                lq = wp.sqrt(qx * qx + qy * qy)
                n = (qx * rh - qy * ax) / lq
                pe = re - lq
            elif qx >= qy:                                                # side (pe = rad - d)
                n = rh
                pe = re - qx
            mu_c = mu_sd + (mu_s - mu_sd) * wp.max(-wp.dot(n, ax), f64(0.0))
            if pe < f64(0.0):
                pe = f64(0.0)
            an = k2 * pe
            dv = n * (dt * an)
            vrel = vn + dv - vs
            vt = vrel - wp.dot(vrel, n) * n
            s = wp.sqrt(wp.dot(vt, vt) + f64(1.0e-30))
            cap = mu_c * an * dt
            dv = dv - vt * (cap / wp.sqrt(s * s + cap * cap + eps_v * eps_v))
            vn = vn + dv
            wp.atomic_add(Fz, 0, (-mi / dt) * dv[2])
    v1[i] = vn
    x1[i] = xi + dt * vn


class Sim:
    """mesh: dict(X0, T, tri, surf, ilow). cfg: physical and numerical constants (see make_cfg)."""

    def __init__(self, mesh, cfg, device=None):
        device = device or cfg.get("device", "cpu")
        self.d = device; self.c = cfg; self.nn = len(mesh["X0"]); self.ne = len(mesh["T"]); self.ilow = int(mesh["ilow"])
        self.tets = wp.array(mesh["T"].astype(np.int32), dtype=wp.int32, device=device); self.tri = wp.array(mesh["tri"].astype(np.int32), dtype=wp.int32, device=device)
        self.ntri = len(mesh["tri"]); self.Rp = np.asarray(cfg.get("R0", np.eye(3)), float); t0 = np.asarray(cfg.get("t0", np.zeros(3)), float)
        Xw = mesh["X0"] @ self.Rp.T + t0; self.tp = t0 + np.array([0.0, 0.0, cfg["zf"] + cfg["gap"] - float(Xw[:, 2].min())])
        if cfg.get("tp") is not None:                                                            # pose fixed by the caller (same for every geometry)
            self.tp = np.asarray(cfg["tp"], float)

    # ---------------------------------------------------------------- rest quantities
    def rest(self, X, theta, grad):
        d, c = self.d, self.c; rg = grad
        R = dict(X=wp.array(np.asarray(X, float), dtype=V3, device=d, requires_grad=rg),
                 lmu=wp.array([theta[0]], dtype=f64, device=d, requires_grad=rg), nu=wp.array([theta[1]], dtype=f64, device=d, requires_grad=rg),
                 Dmi=wp.zeros(self.ne, dtype=wp.mat33d, device=d, requires_grad=rg), vol=wp.zeros(self.ne, dtype=f64, device=d, requires_grad=rg),
                 vsum=wp.zeros(1, dtype=f64, device=d, requires_grad=rg), m=wp.zeros(self.nn, dtype=f64, device=d, requires_grad=rg),
                 area=wp.zeros(self.nn, dtype=f64, device=d, requires_grad=rg), x0=wp.zeros(self.nn, dtype=V3, device=d, requires_grad=rg))
        tape = wp.Tape() if grad else None

        def body():
            wp.launch(k_rest, dim=self.ne, inputs=[R["X"], self.tets], outputs=[R["Dmi"], R["vol"], R["vsum"]], device=d)
            wp.launch(k_mass, dim=self.ne, inputs=[self.tets, R["vol"], R["vsum"], f64(c["M"])], outputs=[R["m"]], device=d)
            wp.launch(k_area, dim=self.ntri, inputs=[R["X"], self.tri], outputs=[R["area"]], device=d)
            wp.launch(k_place, dim=self.nn, inputs=[R["X"], wp.mat33d(*self.Rp.ravel()), V3(*self.tp)], outputs=[R["x0"]], device=d)
        if grad:
            with tape:
                body()
        else:
            body()
        R["tape"] = tape; return R

    # ---------------------------------------------------------------- stepping
    def substep(self, R, x, v, tip, ax, vs, damp, Fz, rg, out=None):
        d, c = self.d, self.c
        if out is None:                                                                          # taped: fresh buffers (the tape keeps every state)
            f = wp.zeros(self.nn, dtype=V3, device=d, requires_grad=rg); x1 = wp.zeros(self.nn, dtype=V3, device=d, requires_grad=rg); v1 = wp.zeros(self.nn, dtype=V3, device=d, requires_grad=rg)
        else:                                                                                    # tape-free: reused buffers
            f, x1, v1 = out; f.zero_()
        wp.launch(k_tets, dim=self.ne, inputs=[x, v, self.tets, R["Dmi"], R["vol"], R["lmu"], R["nu"], f64(c["eta"])], outputs=[f], device=d)
        wp.launch(k_nodes, dim=self.nn, inputs=[x, v, f, R["m"], R["area"], f64(c["dt"]), V3(0.0, 0.0, -c["g"]), f64(damp), f64(c["zf"]), f64(c["mu_f"]), f64(c["kA"]),
                                                V3(*tip), V3(*ax), f64(c["rad"]), f64(c["len"]), V3(*vs), f64(c["mu_s"]), f64(c["mu_sd"]), f64(c.get("eps_v", 0.0)), f64(c.get("re", 0.0))], outputs=[x1, v1, Fz], device=d)
        return x1, v1

    def segment(self, R, x, v, plan, Fz, rg):
        """plan: list of (tip, ax, vs, damp) per substep."""
        if rg:
            for tip, ax, vs, damp in plan:
                x, v = self.substep(R, x, v, tip, ax, vs, damp, Fz, rg)
            return x, v
        if not hasattr(self, "_pp"):
            self._pp = [[wp.zeros(self.nn, dtype=V3, device=self.d) for _ in range(3)] for _ in range(2)]
        for tip, ax, vs, damp in plan:
            b = self._pp[1] if (x.ptr == self._pp[0][1].ptr or v.ptr == self._pp[0][2].ptr) else self._pp[0]
            x, v = self.substep(R, x, v, tip, ax, vs, damp, Fz, False, out=b)
        return x, v

    # ---------------------------------------------------------------- plans
    def settle_plan(self):
        c = self.c; n = int(round(c["settle"] / c["dt"])); far = (0.0, 0.0, 10.0)
        steps = [(far, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), c["settle_damp"])] * n
        return [steps[i:i + c["chunk"]] for i in range(0, n, c["chunk"])]

    def frame_plans(self, tips, axes):
        """tips, axes: (NF + 1, 3) at the frames of one poke (frame 0 = start). Per frame 1..NF: a list of segments (each a list of substeps, at most
        cfg['seg'] long); linear interpolation of tip and axis per substep, as run_poke_v4."""
        c = self.c; sub = c["sub"]; seg = int(c.get("seg", sub)); out = []
        for k in range(1, len(tips)):
            vs = tuple((tips[k] - tips[k - 1]) * c["fps"]); pl = []
            for s in range(sub):
                w = (s + 1) / sub; tp = (1 - w) * tips[k - 1] + w * tips[k]; ux = (1 - w) * axes[k - 1] + w * axes[k]; ux = ux / np.linalg.norm(ux)
                pl.append((tuple(tp), tuple(ux), vs, c["poke_damp"]))
            out.append([pl[i:i + seg] for i in range(0, sub, seg)])
        return out

    # ---------------------------------------------------------------- forward (no tape) with checkpoints
    def forward(self, X, theta, pokes, keep=True):
        """pokes: list of dict(tips, axes). -> dict(F (P, NF+1), xs_settle (nn,3), xs (P, NF+1, nn, 3) frame-end positions, checkpoints per segment)."""
        d = self.d; R = self.rest(X, theta, grad=False); x = wp.clone(R["x0"]); v = wp.zeros(self.nn, dtype=V3, device=d); ck_s = []; Fz = wp.zeros(1, dtype=f64, device=d)
        for pl in self.settle_plan():
            ck_s.append((x.numpy().copy(), v.numpy().copy())); x, v = self.segment(R, x, v, pl, Fz, False)
        xs_settle, vs_settle = x.numpy().copy(), v.numpy().copy(); out = dict(xs_settle=xs_settle, vs_settle=vs_settle, ck_s=ck_s, F=[], xs=[], ck_f=[])
        for pk in pokes:
            x = wp.array(xs_settle, dtype=V3, device=d); v = wp.array(vs_settle, dtype=V3, device=d); F = [0.0]; xs = [xs_settle]; ck = []
            for segs in self.frame_plans(pk["tips"], pk["axes"]):
                Fz = wp.zeros(1, dtype=f64, device=d); cks = []
                for pl in segs:
                    cks.append((x.numpy().copy(), v.numpy().copy())); x, v = self.segment(R, x, v, pl, Fz, False)
                ck.append(cks); F.append(float(Fz.numpy()[0]) / self.c["sub"]); xs.append(x.numpy().copy())
            out["F"].append(np.array(F)); out["xs"].append(np.array(xs)); out["ck_f"].append(ck)
        out["theta"] = np.array(theta, float); out["X"] = np.array(X, float); return out

    # ---------------------------------------------------------------- backward
    def backward(self, fw, pokes, seed_F, seed_xs, seed_settle):
        """seed_F (P, NF+1): dL/dF; seed_xs (P, NF+1, nn, 3): dL/d(frame-end positions); seed_settle (nn, 3): dL/d(settled positions)
        (free frames). -> dict(gX (nn, 3), gtheta (2,))."""
        d = self.d; sub = self.c["sub"]; R = self.rest(fw["X"], fw["theta"], grad=True)
        new = lambda a: wp.array(a, dtype=V3, device=d, requires_grad=True)
        adj_xs = np.array(seed_settle, float).copy(); adj_vs = np.zeros((self.nn, 3))
        for p, pk in enumerate(pokes):
            plans = self.frame_plans(pk["tips"], pk["axes"]); ax_ = np.zeros((self.nn, 3)); av_ = np.zeros((self.nn, 3))
            for k in range(len(plans), 0, -1):
                segs = plans[k - 1]
                for si in range(len(segs) - 1, -1, -1):
                    x0n, v0n = fw["ck_f"][p][k - 1][si]; xa, va = new(x0n), new(v0n); Fz = wp.zeros(1, dtype=f64, device=d, requires_grad=True); tape = wp.Tape()
                    with tape:
                        xe, ve = self.segment(R, xa, va, segs[si], Fz, True)
                    sx = ax_ + (np.array(seed_xs[p][k], float) if si == len(segs) - 1 else 0.0)            # frame-end seed on the last segment of the frame
                    tape.backward(grads={xe: wp.array(sx, dtype=V3, device=d), ve: wp.array(av_, dtype=V3, device=d), Fz: wp.array([seed_F[p][k] / sub], dtype=f64, device=d)})
                    ax_ = xa.grad.numpy().copy(); av_ = va.grad.numpy().copy(); del tape          # not tape.reset(): reset() zeroes the gradients of every recorded array, shared parameters included
            adj_xs += ax_; adj_vs += av_                                                         # the poke starts from the settled state
        chunks = self.settle_plan(); Fz = wp.zeros(1, dtype=f64, device=d, requires_grad=True)
        for ci in range(len(chunks) - 1, -1, -1):
            if ci == 0:
                xa = R["x0"]; va = wp.zeros(self.nn, dtype=V3, device=d, requires_grad=True)      # first chunk starts from the rest-tape output
            else:
                xa, va = new(fw["ck_s"][ci][0]), new(fw["ck_s"][ci][1])
            tape = wp.Tape()
            with tape:
                xe, ve = self.segment(R, xa, va, chunks[ci], Fz, True)
            tape.backward(grads={xe: wp.array(adj_xs, dtype=V3, device=d), ve: wp.array(adj_vs, dtype=V3, device=d)})
            if ci > 0:
                adj_xs = xa.grad.numpy().copy(); adj_vs = va.grad.numpy().copy()
            del tape
        R["tape"].backward()                                                                     # adjoints of Dmi, vol, m, area, x0 -> X
        return dict(gX=R["X"].grad.numpy().copy(), gtheta=np.array([R["lmu"].grad.numpy()[0], R["nu"].grad.numpy()[0]]))

    # ---------------------------------------------------------------- reference: one tape over everything (small runs only)
    def full_tape_grad(self, X, theta, pokes, seed_F, seed_xs, seed_settle):
        d = self.d; sub = self.c["sub"]; R = self.rest(X, theta, grad=True); tape = R["tape"]; seeds = {}
        with tape:
            x, v = R["x0"], wp.zeros(self.nn, dtype=V3, device=d, requires_grad=True); Fz = wp.zeros(1, dtype=f64, device=d, requires_grad=True)
            for pl in self.settle_plan():
                x, v = self.segment(R, x, v, pl, Fz, True)
            xs_, vs_ = x, v; seeds[xs_] = np.array(seed_settle, float)
            for p, pk in enumerate(pokes):
                x, v = xs_, vs_
                for k, segs in enumerate(self.frame_plans(pk["tips"], pk["axes"]), start=1):
                    for pl in segs:
                        Fz = wp.zeros(1, dtype=f64, device=d, requires_grad=True); x, v = self.segment(R, x, v, pl, Fz, True); seeds[Fz] = np.array([seed_F[p][k] / sub])
                    seeds[x] = seeds.get(x, 0.0) + np.array(seed_xs[p][k], float)
        tape.backward(grads={a: wp.array(g, dtype=(f64 if a.dtype == f64 else V3), device=d) for a, g in seeds.items()})
        return dict(gX=R["X"].grad.numpy().copy(), gtheta=np.array([R["lmu"].grad.numpy()[0], R["nu"].grad.numpy()[0]]))
