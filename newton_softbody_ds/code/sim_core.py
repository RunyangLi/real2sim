"""Batched VBD simulation of one material group: W worlds, each with one soft tet mesh, a table plane
and kinematic tool shapes that follow per-world prescribed trajectories.
Outputs per frame: vertex positions; at the force rate: tool force/torque, table force, momentum residual."""
import time, numpy as np, warp as wp, newton
from newton.solvers import SolverVBD, SolverBase
from common import lame, G

ROLE_TABLE, ROLE_TOOL, ROLE_OTHER = 0, 1, 2


@wp.kernel
def k_acc_contact(count: wp.array[int], shape: wp.array[int], cf: wp.array[wp.spatial_vector], cf_off: int,
                  cpos: wp.array[wp.vec3], shape_world: wp.array[wp.int32], shape_role: wp.array[wp.int32],
                  tool_ref: wp.array[wp.vec3], scale: float, F: wp.array2d[wp.vec3], Tq: wp.array[wp.vec3]):
    i = wp.tid()
    if i >= count[0]:
        return
    s = shape[i]
    if s < 0:
        return
    w = shape_world[s]; r = shape_role[s]
    if w < 0 or r > 1:
        return
    f = cf[cf_off + i]
    fs = -wp.vec3(f[0], f[1], f[2])  # force ON THE SOFT BODY from this shape
    wp.atomic_add(F, w, r, fs * scale)
    if r == 1:  # torque of the force on the TOOL (= -fs) about the tool reference point
        wp.atomic_add(Tq, w, wp.cross(cpos[i] - tool_ref[w], -fs) * scale)


@wp.kernel
def k_momentum(qd: wp.array[wp.vec3], mass: wp.array[float], pw: wp.array[wp.int32], P: wp.array[wp.vec3]):
    i = wp.tid()
    wp.atomic_add(P, pw[i], qd[i] * mass[i])


@wp.kernel
def k_contact_world_pos(count: wp.array[int], shape: wp.array[int], shape_body: wp.array[wp.int32],
                        body_q: wp.array[wp.transform], bpos: wp.array[wp.vec3], out: wp.array[wp.vec3]):
    i = wp.tid()
    if i >= count[0]:
        return
    s = shape[i]
    if s < 0:
        return
    b = shape_body[s]
    if b >= 0:
        out[i] = wp.transform_point(body_q[b], bpos[i])
    else:
        out[i] = bpos[i]


class Group:
    """worlds: list of dict(V, T, E, nu, rho, damp, mu_table, mu_tool, q0 (4x4 or (pos, quat)), v0)
    tools: list of dict(kind='cylinder'|'box', size=(...)) shared by all worlds (same geometry).
    Tool poses are supplied per substep by a callback pose_fn(t) -> array (W, ntool, 7) [px,py,pz,qx,qy,qz,qw]."""

    def __init__(self, worlds, tools, device="cuda:0", iterations=20, particle_radius=0.001, contact_ke=2e4,
                 contact_kd=0.0, soft_contact_gap=0.005, full_surface=False, gravity=-G, table_z=0.0, extra_world_fn=None):
        self.W = len(worlds); self.tools = tools; self.device = device
        b = newton.ModelBuilder(gravity=(0.0, 0.0, gravity))
        self.vstart = []; self.nv = []
        for wi, w in enumerate(worlds):
            sb = newton.ModelBuilder(gravity=(0.0, 0.0, gravity))
            # contact stiffness: Newton averages particle-side and shape-side ke; with per-world "ke" the particle side is set to 0
            # and the shapes carry 2*ke so that the effective penalty of this world is exactly ke
            kw = 2.0 * float(w["ke"]) if "ke" in w else contact_ke
            tc = newton.ModelBuilder.ShapeConfig(); tc.mu = float(w["mu_table"]) ** 2; tc.ke = kw; tc.kd = contact_kd
            sb.add_shape_plane(plane=(0.0, 0.0, 1.0, -table_z), body=-1, width=0.0, length=0.0, cfg=tc, label="table")
            mu, lam = lame(w["E"], w["nu"])
            V = np.asarray(w["V"], np.float64)
            sb.add_soft_mesh(pos=wp.vec3(0, 0, 0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(*w.get("v0", (0, 0, 0))),
                             vertices=V.tolist(), indices=np.asarray(w["T"]).flatten().tolist(), density=float(w["rho"]),
                             k_mu=float(mu), k_lambda=float(lam), k_damp=float(w.get("damp", 0.0)),
                             particle_radius=particle_radius, color=w.get("color", (0.8, 0.6, 0.4)))
            for ti, t in enumerate(tools):
                body = sb.add_body(xform=wp.transform(wp.vec3(0, 0, 5.0 + ti), wp.quat_identity()), label=f"tool{ti}")
                rc = newton.ModelBuilder.ShapeConfig(); rc.mu = float(w["mu_tool"]) ** 2; rc.ke = kw; rc.kd = contact_kd
                rc.has_shape_collision = False; rc.density = 1000.0
                if t["kind"] == "cylinder":
                    sb.add_shape_cylinder(body, xform=wp.transform(wp.vec3(0.0, 0.0, float(t.get("offset", 0.0))), wp.quat_identity()),
                                          radius=t["radius"], half_height=t["half_height"], cfg=rc, label=f"tool{ti}",
                                          color=t.get("color", (0.3, 0.7, 0.9)))
                else:
                    hx, hy, hz = t["half"]
                    sb.add_shape_box(body, hx=hx, hy=hy, hz=hz, cfg=rc, label=f"tool{ti}", color=t.get("color", (0.3, 0.7, 0.9)))
            if extra_world_fn is not None:
                extra_world_fn(sb, wi)
            b.add_world(sb)
            self.nv.append(len(V))
        b.color()
        m = b.finalize(device=device)
        m.soft_contact_ke = 0.0 if any("ke" in w for w in worlds) else contact_ke
        m.soft_contact_kd = contact_kd; m.soft_contact_mu = 1.0
        self.model = m
        pw = m.particle_world.numpy(); self.pw = pw
        self.vstart = np.searchsorted(pw, np.arange(self.W))
        labels = list(m.shape_label) if hasattr(m, "shape_label") else [""] * m.shape_count
        role = np.full(m.shape_count, ROLE_OTHER, np.int32)
        for s, lab in enumerate(labels):
            base = str(lab).split("/")[-1]
            if base == "table":
                role[s] = ROLE_TABLE
            elif base.startswith("tool"):
                role[s] = ROLE_TOOL
        self.shape_role = wp.array(role, dtype=wp.int32, device=device)
        self.ntool_bodies = len(tools)
        # bodies: per world, tool bodies first (added first in each world builder)
        bw = m.body_world.numpy(); self.tool_body_idx = np.stack([np.where(bw == w)[0][:len(tools)] for w in range(self.W)]) if tools else None
        self.cp = newton.CollisionPipeline(m, soft_contact_gap=soft_contact_gap, enable_rigid_soft_full_surface_contact=full_surface)
        self.contacts = self.cp.contacts()
        self.solver = SolverVBD(m, iterations=iterations, integrate_with_external_rigid_solver=True)
        self.obs = self.solver.observables({SolverBase.ObservableKind.CONTACT_F}, contacts=self.contacts)
        self.s0, self.s1, self.ctl = m.state(), m.state(), m.control()
        self.mass_w = np.bincount(pw, m.particle_mass.numpy(), self.W)
        self.F = wp.zeros((self.W, 2), dtype=wp.vec3, device=device)
        self.Tq = wp.zeros(self.W, dtype=wp.vec3, device=device)
        self.P = wp.zeros(self.W, dtype=wp.vec3, device=device)
        self.cpos = wp.zeros(self.contacts.soft_contact_max, dtype=wp.vec3, device=device)
        self.tool_ref = wp.zeros(self.W, dtype=wp.vec3, device=device)

    def set_initial(self, q_list):
        """q_list[w]: (N,3) initial vertex positions for world w."""
        q = self.s0.particle_q.numpy()
        for w, qq in enumerate(q_list):
            q[self.vstart[w]:self.vstart[w] + len(qq)] = qq
        self.s0.particle_q.assign(q); self.s1.particle_q.assign(q)

    def _set_tools(self, st, poses, vels):
        if self.tool_body_idx is None:
            return
        q = st.body_q.numpy(); qd = st.body_qd.numpy()
        q[self.tool_body_idx.ravel()] = poses.reshape(-1, 7); qd[self.tool_body_idx.ravel()] = vels.reshape(-1, 6)
        st.body_q.assign(q); st.body_qd.assign(qd)

    def momentum(self):
        self.P.zero_()
        wp.launch(k_momentum, dim=self.model.particle_count, inputs=[self.s0.particle_qd, self.model.particle_mass, self.model.particle_world, self.P], device=self.device)
        return self.P.numpy().astype(np.float64)

    def run(self, fps, n_frames, substeps, pose_fn, force_hz=120, frame_cb=None, stop_fn=None):
        """pose_fn(t)-> (poses (W,ntool,7), vels (W,ntool,6)); returns dict of arrays.
        frame_cb(f, positions(W list)) optional. stop_fn(f, out) -> bool for early abort (e.g. NaN)."""
        m = self.model; dt = 1.0 / fps / substeps
        per = substeps * fps // force_hz
        assert (substeps * fps) % force_hz == 0, "substeps*fps must be a multiple of force_hz"
        nfs = n_frames * force_hz // fps
        Fout = np.zeros((nfs, self.W, 2, 3)); Tout = np.zeros((nfs, self.W, 3)); Pout = np.zeros((nfs + 1, self.W, 3))
        X = np.zeros((n_frames + 1, m.particle_count, 3), np.float32)
        X[0] = self.s0.particle_q.numpy(); Pout[0] = self.momentum()
        R = self.contacts.rigid_contact_max
        t0 = time.time(); k = 0
        for f in range(n_frames):
            for ss in range(substeps):
                t = (f * substeps + ss) * dt
                pa, va = pose_fn(t); pb, vb = pose_fn(t + dt)
                self._set_tools(self.s0, pa, va); self._set_tools(self.s1, pb, vb)
                if self.tool_body_idx is not None:
                    self.tool_ref.assign(pb[:, 0, :3].astype(np.float32))
                self.cp.collide(self.s0, self.contacts)
                self.solver.step(self.s0, self.s1, self.ctl, self.contacts, dt, observables=self.obs)
                self.s0, self.s1 = self.s1, self.s0
                wp.launch(k_contact_world_pos, dim=self.contacts.soft_contact_max,
                          inputs=[self.contacts.soft_contact_count, self.contacts.soft_contact_shape, m.shape_body, self.s0.body_q,
                                  self.contacts.soft_contact_body_pos, self.cpos], device=self.device)
                wp.launch(k_acc_contact, dim=self.contacts.soft_contact_max,
                          inputs=[self.contacts.soft_contact_count, self.contacts.soft_contact_shape, self.obs.contact_f, R, self.cpos,
                                  m.shape_world, self.shape_role, self.tool_ref, 1.0 / per, self.F, self.Tq], device=self.device)
                if (ss + 1) % per == 0:
                    Fout[k] = self.F.numpy(); Tout[k] = self.Tq.numpy(); self.F.zero_(); self.Tq.zero_()
                    k += 1; Pout[k] = self.momentum()
            X[f + 1] = self.s0.particle_q.numpy()
            if frame_cb is not None:
                frame_cb(f, X[f + 1])
            if stop_fn is not None and stop_fn(f, X[f + 1]):
                return dict(X=X[:f + 2], F=Fout[:k], T=Tout[:k], P=Pout[:k + 1], wall=time.time() - t0, aborted=True)
        return dict(X=X, F=Fout, T=Tout, P=Pout, wall=time.time() - t0, aborted=False)

    def split(self, X):
        return [X[..., self.vstart[w]:self.vstart[w] + self.nv[w], :] for w in range(self.W)]

    def balance(self, out, force_hz=120):
        """Momentum residual per force sample: dP/dt - (F_tool + F_table + M g)."""
        dPdt = np.diff(out["P"], axis=0) * force_hz
        grav = np.zeros((1, self.W, 3)); grav[0, :, 2] = -self.mass_w * G
        Fsum = out["F"][:, :, 0] + out["F"][:, :, 1]
        return dPdt - (Fsum + grav), Fsum


# ---------------------------------------------------------------- graph-captured runner
@wp.kernel
def k_set_tools(kstep: wp.array[int], ptab: wp.array2d[wp.transform], vtab: wp.array2d[wp.spatial_vector],
                bidx: wp.array[int], bworld: wp.array[int], q_in: wp.array[wp.transform], qd_in: wp.array[wp.spatial_vector],
                q_out: wp.array[wp.transform], qd_out: wp.array[wp.spatial_vector], tool_ref: wp.array[wp.vec3]):
    j = wp.tid(); k = kstep[0]; b = bidx[j]
    q_in[b] = ptab[k, j]; qd_in[b] = vtab[k, j]
    q_out[b] = ptab[k + 1, j]; qd_out[b] = vtab[k + 1, j]
    w = bworld[j]
    if w >= 0:
        tool_ref[w] = wp.transform_get_translation(ptab[k + 1, j])


@wp.kernel
def k_acc_contact_s(kstep: wp.array[int], per: int, count: wp.array[int], shape: wp.array[int], cf: wp.array[wp.spatial_vector], cf_off: int,
                    cpos: wp.array[wp.vec3], shape_world: wp.array[wp.int32], shape_role: wp.array[wp.int32],
                    tool_ref: wp.array[wp.vec3], scale: float, F: wp.array3d[wp.vec3], Tq: wp.array2d[wp.vec3]):
    i = wp.tid()
    if i >= count[0]:
        return
    s = shape[i]
    if s < 0:
        return
    w = shape_world[s]; r = shape_role[s]
    if w < 0 or r > 1:
        return
    smp = kstep[0] / per
    f = cf[cf_off + i]
    fs = -wp.vec3(f[0], f[1], f[2])
    wp.atomic_add(F, smp, w, r, fs * scale)
    if r == 1:
        wp.atomic_add(Tq, smp, w, wp.cross(cpos[i] - tool_ref[w], -fs) * scale)


@wp.kernel
def k_momentum_s(kstep: wp.array[int], per: int, qd: wp.array[wp.vec3], mass: wp.array[float], pw: wp.array[wp.int32], P: wp.array2d[wp.vec3]):
    i = wp.tid(); k = kstep[0]
    if (k + 1) % per == 0:
        wp.atomic_add(P, (k + 1) / per, pw[i], qd[i] * mass[i])


@wp.kernel
def k_inc(kstep: wp.array[int]):
    kstep[0] = kstep[0] + 1


@wp.kernel
def k_store_frame(fidx: wp.array[int], q: wp.array[wp.vec3], X: wp.array2d[wp.vec3]):
    i = wp.tid()
    X[fidx[0], i] = q[i]


@wp.kernel
def k_inc_frame(fidx: wp.array[int]):
    fidx[0] = fidx[0] + 1


def _run_graph(self, fps, n_frames, substeps, pose_tab, vel_tab, force_hz=120, nan_check_every=15, use_graph=True):
    """pose_tab: (n_frames*substeps+1, W, ntool, 7) [p, q(xyzw)]; vel_tab: same with 6 (lin, ang) -- poses at every substep boundary."""
    m = self.model; dev = self.device; dt = 1.0 / fps / substeps
    assert substeps % 2 == 0, "substeps must be even (state double-buffering inside the captured frame)"
    assert (substeps * fps) % force_hz == 0
    per = substeps * fps // force_hz; nfs = n_frames * force_hz // fps; N = n_frames * substeps
    nb = 0 if self.tool_body_idx is None else self.tool_body_idx.size
    if nb:
        assert pose_tab.shape[0] >= N + 1
        ptab = wp.array(pose_tab.reshape(pose_tab.shape[0], nb, 7).astype(np.float32), dtype=wp.transform, device=dev)
        vtab = wp.array(vel_tab.reshape(vel_tab.shape[0], nb, 6).astype(np.float32), dtype=wp.spatial_vector, device=dev)
        bidx = wp.array(self.tool_body_idx.ravel().astype(np.int32), dtype=int, device=dev)
        nt = self.tool_body_idx.shape[1]
        bworld = wp.array(np.array([w if t == 0 else -1 for w in range(self.W) for t in range(nt)], np.int32), dtype=int, device=dev)
    kstep = wp.zeros(1, dtype=int, device=dev); fidx = wp.zeros(1, dtype=int, device=dev)
    Fd = wp.zeros((nfs + 1, self.W, 2), dtype=wp.vec3, device=dev); Td = wp.zeros((nfs + 1, self.W), dtype=wp.vec3, device=dev)
    Pd = wp.zeros((nfs + 1, self.W), dtype=wp.vec3, device=dev)
    Xd = wp.zeros((n_frames + 1, m.particle_count), dtype=wp.vec3, device=dev)
    R = self.contacts.rigid_contact_max
    # initial momentum and positions
    wp.launch(k_momentum, dim=m.particle_count, inputs=[self.s0.particle_qd, m.particle_mass, m.particle_world, Pd[0]], device=dev)
    wp.launch(k_store_frame, dim=m.particle_count, inputs=[fidx, self.s0.particle_q, Xd], device=dev)
    wp.launch(k_inc_frame, dim=1, inputs=[fidx], device=dev)

    def substep(sa, sb):
        if nb:
            wp.launch(k_set_tools, dim=nb, inputs=[kstep, ptab, vtab, bidx, bworld, sa.body_q, sa.body_qd, sb.body_q, sb.body_qd, self.tool_ref], device=dev)
        self.cp.collide(sa, self.contacts)
        self.solver.step(sa, sb, self.ctl, self.contacts, dt, observables=self.obs)
        wp.launch(k_contact_world_pos, dim=self.contacts.soft_contact_max,
                  inputs=[self.contacts.soft_contact_count, self.contacts.soft_contact_shape, m.shape_body, sb.body_q,
                          self.contacts.soft_contact_body_pos, self.cpos], device=dev)
        wp.launch(k_acc_contact_s, dim=self.contacts.soft_contact_max,
                  inputs=[kstep, per, self.contacts.soft_contact_count, self.contacts.soft_contact_shape, self.obs.contact_f, R, self.cpos,
                          m.shape_world, self.shape_role, self.tool_ref, 1.0 / per, Fd, Td], device=dev)
        wp.launch(k_momentum_s, dim=m.particle_count, inputs=[kstep, per, sb.particle_qd, m.particle_mass, m.particle_world, Pd], device=dev)
        wp.launch(k_inc, dim=1, inputs=[kstep], device=dev)

    def frame():
        for ss in range(substeps):
            if ss % 2 == 0:
                substep(self.s0, self.s1)
            else:
                substep(self.s1, self.s0)
        wp.launch(k_store_frame, dim=m.particle_count, inputs=[fidx, self.s0.particle_q, Xd], device=dev)
        wp.launch(k_inc_frame, dim=1, inputs=[fidx], device=dev)

    t0 = time.time(); aborted = False; graph = None
    for f in range(n_frames):
        if f == 0 or not use_graph or not wp.get_device(dev).is_cuda:
            frame()
        else:
            if graph is None:
                with wp.ScopedCapture(device=dev) as cap:
                    frame()
                graph = cap.graph
            wp.capture_launch(graph)
        if (f + 1) % nan_check_every == 0 or f == n_frames - 1:
            if not np.isfinite(Xd[f + 1].numpy()).all():
                aborted = True; break
    wp.synchronize_device(dev)
    nf = f + 2 if aborted else n_frames + 1
    X = Xd.numpy()[:nf]; Fo = Fd.numpy()[:nfs]; To = Td.numpy()[:nfs]; Po = Pd.numpy()[:nfs + 1].astype(np.float64)
    if aborted:
        ns = (nf - 1) * force_hz // fps; Fo, To, Po = Fo[:ns], To[:ns], Po[:ns + 1]
    return dict(X=X, F=Fo, T=To, P=Po, wall=time.time() - t0, aborted=aborted)


Group.run_graph = _run_graph


def pose_table(pose_fn, fps, n_frames, substeps):
    """sample a pose_fn(t)->(poses (W,nt,7), vels (W,nt,6)) at every substep boundary"""
    N = n_frames * substeps; dt = 1.0 / fps / substeps
    P0, V0 = pose_fn(0.0); P = np.zeros((N + 1,) + P0.shape); V = np.zeros((N + 1,) + V0.shape)
    for k in range(N + 1):
        P[k], V[k] = pose_fn(k * dt)
    return P, V


def _run_pilot(self, fps, n_frames, substeps, sample_cb, force_hz=120):
    """Closed-loop run (1+ worlds): after every force sample i the host callback
    sample_cb(i, F_sample (W,2,3)) -> (poses (per+1, W, ntool, 7), vels (per+1, W, ntool, 6)) for the substep
    boundaries of sample i+1, or None to stop. The poses of sample 0 come from sample_cb(-1, None).
    Returns the realised pose table (to replay) plus the usual outputs."""
    m = self.model; dev = self.device; dt = 1.0 / fps / substeps
    per = substeps * fps // force_hz; assert per % 2 == 0 and (substeps * fps) % force_hz == 0
    spf = force_hz // fps; nfs = n_frames * spf; N = n_frames * substeps
    nb = self.tool_body_idx.size; nt = self.tool_body_idx.shape[1]
    PT = np.zeros((N + 1, self.W, nt, 7)); VT = np.zeros((N + 1, self.W, nt, 6))
    ptab = wp.zeros((N + 1, nb), dtype=wp.transform, device=dev); vtab = wp.zeros((N + 1, nb), dtype=wp.spatial_vector, device=dev)
    bidx = wp.array(self.tool_body_idx.ravel().astype(np.int32), dtype=int, device=dev)
    bworld = wp.array(np.array([w if t == 0 else -1 for w in range(self.W) for t in range(nt)], np.int32), dtype=int, device=dev)
    kstep = wp.zeros(1, dtype=int, device=dev); fidx = wp.zeros(1, dtype=int, device=dev)
    Fd = wp.zeros((nfs + 1, self.W, 2), dtype=wp.vec3, device=dev); Td = wp.zeros((nfs + 1, self.W), dtype=wp.vec3, device=dev)
    Pd = wp.zeros((nfs + 1, self.W), dtype=wp.vec3, device=dev); Xd = wp.zeros((n_frames + 1, m.particle_count), dtype=wp.vec3, device=dev)
    R = self.contacts.rigid_contact_max
    wp.launch(k_momentum, dim=m.particle_count, inputs=[self.s0.particle_qd, m.particle_mass, m.particle_world, Pd[0]], device=dev)
    wp.launch(k_store_frame, dim=m.particle_count, inputs=[fidx, self.s0.particle_q, Xd], device=dev)
    wp.launch(k_inc_frame, dim=1, inputs=[fidx], device=dev)

    def put(i, P, V):
        a = i * per; PT[a:a + per + 1] = P; VT[a:a + per + 1] = V
        ptab[a:a + per + 1].assign(P.reshape(per + 1, nb, 7).astype(np.float32)); vtab[a:a + per + 1].assign(V.reshape(per + 1, nb, 6).astype(np.float32))

    def substep(sa, sb):
        wp.launch(k_set_tools, dim=nb, inputs=[kstep, ptab, vtab, bidx, bworld, sa.body_q, sa.body_qd, sb.body_q, sb.body_qd, self.tool_ref], device=dev)
        self.cp.collide(sa, self.contacts)
        self.solver.step(sa, sb, self.ctl, self.contacts, dt, observables=self.obs)
        wp.launch(k_contact_world_pos, dim=self.contacts.soft_contact_max,
                  inputs=[self.contacts.soft_contact_count, self.contacts.soft_contact_shape, m.shape_body, sb.body_q,
                          self.contacts.soft_contact_body_pos, self.cpos], device=dev)
        wp.launch(k_acc_contact_s, dim=self.contacts.soft_contact_max,
                  inputs=[kstep, per, self.contacts.soft_contact_count, self.contacts.soft_contact_shape, self.obs.contact_f, R, self.cpos,
                          m.shape_world, self.shape_role, self.tool_ref, 1.0 / per, Fd, Td], device=dev)
        wp.launch(k_momentum_s, dim=m.particle_count, inputs=[kstep, per, sb.particle_qd, m.particle_mass, m.particle_world, Pd], device=dev)
        wp.launch(k_inc, dim=1, inputs=[kstep], device=dev)

    def sample():
        for ss in range(per):
            substep(self.s0, self.s1) if ss % 2 == 0 else substep(self.s1, self.s0)

    P, V = sample_cb(-1, None); put(0, P, V)
    graph = None; t0 = time.time(); ns_done = 0; aborted = False
    for i in range(nfs):
        if i == 0 or not wp.get_device(dev).is_cuda:
            sample()
        else:
            if graph is None:
                with wp.ScopedCapture(device=dev) as cap:
                    sample()
                graph = cap.graph
            wp.capture_launch(graph)
        ns_done = i + 1
        if (i + 1) % spf == 0:
            wp.launch(k_store_frame, dim=m.particle_count, inputs=[fidx, self.s0.particle_q, Xd], device=dev)
            wp.launch(k_inc_frame, dim=1, inputs=[fidx], device=dev)
        Fi = Fd[i].numpy()
        if not np.isfinite(Fi).all():
            aborted = True; break
        if i + 1 < nfs:
            nxt = sample_cb(i, Fi)
            if nxt is None:
                break
            put(i + 1, *nxt)
    wp.synchronize_device(dev)
    nfr = ns_done // spf
    out = dict(X=Xd.numpy()[:nfr + 1], F=Fd.numpy()[:nfr * spf], T=Td.numpy()[:nfr * spf], P=Pd.numpy()[:nfr * spf + 1].astype(np.float64),
               wall=time.time() - t0, aborted=aborted, PT=PT[:nfr * substeps + 1], VT=VT[:nfr * substeps + 1], n_frames=nfr)
    return out


Group.run_pilot = _run_pilot


# ---------------------------------------------------------------- adaptive (two-rate) runner for drops
@wp.kernel
def k_acc_contact_a(kframe: wp.array[int], ksub: wp.array[int], per: int, spf: int, count: wp.array[int], shape: wp.array[int],
                    cf: wp.array[wp.spatial_vector], cf_off: int, shape_world: wp.array[wp.int32], shape_role: wp.array[wp.int32],
                    scale: float, F: wp.array3d[wp.vec3]):
    i = wp.tid()
    if i >= count[0]:
        return
    s = shape[i]
    if s < 0:
        return
    w = shape_world[s]; r = shape_role[s]
    if w < 0 or r > 1:
        return
    smp = kframe[0] * spf + ksub[0] / per
    f = cf[cf_off + i]
    wp.atomic_add(F, smp, w, r, -wp.vec3(f[0], f[1], f[2]) * scale)


@wp.kernel
def k_momentum_a(kframe: wp.array[int], ksub: wp.array[int], per: int, spf: int, qd: wp.array[wp.vec3], mass: wp.array[float],
                 pw: wp.array[wp.int32], P: wp.array2d[wp.vec3]):
    i = wp.tid(); k = ksub[0]
    if (k + 1) % per == 0:
        wp.atomic_add(P, kframe[0] * spf + (k + 1) / per, pw[i], qd[i] * mass[i])


@wp.kernel
def k_frame_end(kframe: wp.array[int], ksub: wp.array[int]):
    kframe[0] = kframe[0] + 1; ksub[0] = 0


@wp.kernel
def k_zpred(q: wp.array[wp.vec3], qd: wp.array[wp.vec3], look: float, out: wp.array[float]):
    i = wp.tid()
    vz = wp.min(qd[i][2], 0.0)
    wp.atomic_min(out, 0, q[i][2] + vz * look)


def _run_graph_adaptive(self, fps, n_frames, S_low, S_high, z_switch=0.03, force_hz=120, use_graph=True):
    """No tools. Frames whose predicted lowest point (z + min(vz,0)*1.5/fps over all worlds) is above z_switch use S_low
    substeps (free flight: keeps g*dt^2 well above float32 resolution); all other frames use S_high."""
    m = self.model; dev = self.device; spf = force_hz // fps; nfs = n_frames * spf
    assert S_low % 2 == 0 and S_high % 2 == 0 and (S_low * fps) % force_hz == 0 and (S_high * fps) % force_hz == 0
    kframe = wp.zeros(1, dtype=int, device=dev); ksub = wp.zeros(1, dtype=int, device=dev); fidx = wp.zeros(1, dtype=int, device=dev)
    Fd = wp.zeros((nfs + 1, self.W, 2), dtype=wp.vec3, device=dev); Pd = wp.zeros((nfs + 1, self.W), dtype=wp.vec3, device=dev)
    Xd = wp.zeros((n_frames + 1, m.particle_count), dtype=wp.vec3, device=dev); zp = wp.zeros(1, dtype=float, device=dev)
    R = self.contacts.rigid_contact_max
    wp.launch(k_momentum, dim=m.particle_count, inputs=[self.s0.particle_qd, m.particle_mass, m.particle_world, Pd[0]], device=dev)
    wp.launch(k_store_frame, dim=m.particle_count, inputs=[fidx, self.s0.particle_q, Xd], device=dev)
    wp.launch(k_inc_frame, dim=1, inputs=[fidx], device=dev)

    def substep(sa, sb, dt, per):
        self.cp.collide(sa, self.contacts)
        self.solver.step(sa, sb, self.ctl, self.contacts, dt, observables=self.obs)
        wp.launch(k_acc_contact_a, dim=self.contacts.soft_contact_max,
                  inputs=[kframe, ksub, per, spf, self.contacts.soft_contact_count, self.contacts.soft_contact_shape, self.obs.contact_f, R,
                          m.shape_world, self.shape_role, 1.0 / per, Fd], device=dev)
        wp.launch(k_momentum_a, dim=m.particle_count, inputs=[kframe, ksub, per, spf, sb.particle_qd, m.particle_mass, m.particle_world, Pd], device=dev)
        wp.launch(k_inc, dim=1, inputs=[ksub], device=dev)

    def frame(S):
        dt = 1.0 / fps / S; per = S * fps // force_hz
        for ss in range(S):
            substep(self.s0, self.s1, dt, per) if ss % 2 == 0 else substep(self.s1, self.s0, dt, per)
        wp.launch(k_store_frame, dim=m.particle_count, inputs=[fidx, self.s0.particle_q, Xd], device=dev)
        wp.launch(k_inc_frame, dim=1, inputs=[fidx], device=dev)
        wp.launch(k_frame_end, dim=1, inputs=[kframe, ksub], device=dev)

    graphs = {}; warmed = set(); rates = []; t0 = time.time(); aborted = False
    for f in range(n_frames):
        zp.fill_(1e9)
        wp.launch(k_zpred, dim=m.particle_count, inputs=[self.s0.particle_q, self.s0.particle_qd, 1.5 / fps, zp], device=dev)
        S = S_low if float(zp.numpy()[0]) > z_switch else S_high; rates.append(S)
        if not use_graph or not wp.get_device(dev).is_cuda or S not in warmed:
            frame(S); warmed.add(S)
        else:
            if S not in graphs:
                with wp.ScopedCapture(device=dev) as cap:
                    frame(S)
                graphs[S] = cap.graph
            wp.capture_launch(graphs[S])
        if (f + 1) % 15 == 0 or f == n_frames - 1:
            if not np.isfinite(Xd[f + 1].numpy()).all():
                aborted = True; break
    wp.synchronize_device(dev)
    nf = f + 2 if aborted else n_frames + 1; ns = (nf - 1) * spf
    return dict(X=Xd.numpy()[:nf], F=Fd.numpy()[:ns], T=np.zeros((ns, self.W, 3)), P=Pd.numpy()[:ns + 1].astype(np.float64),
                wall=time.time() - t0, aborted=aborted, rates=np.array(rates))


Group.run_graph_adaptive = _run_graph_adaptive
