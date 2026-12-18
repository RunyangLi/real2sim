"""Batched VBD simulation of one material group: W worlds, each with one soft tet mesh, a table plane
and kinematic tool shapes that follow per-world prescribed trajectories.
Outputs per frame: vertex positions; at the force rate: tool force/torque, table force, momentum residual."""
import os, time, numpy as np, warp as wp, newton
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
                 contact_kd=0.0, soft_contact_gap=0.005, full_surface=(os.environ.get("NSD_FULLSURF", "1") == "1"), gravity=-G, table_z=0.0, extra_world_fn=None):
        self.W = len(worlds); self.tools = tools; self.device = device
        b = newton.ModelBuilder(gravity=(0.0, 0.0, gravity))
        self.vstart = []; self.nv = []
        for wi, w in enumerate(worlds):
            sb = newton.ModelBuilder(gravity=(0.0, 0.0, gravity))
            tc = newton.ModelBuilder.ShapeConfig(); tc.mu = float(w["mu_table"]) ** 2; tc.ke = contact_ke; tc.kd = contact_kd
            sb.add_shape_plane(plane=(0.0, 0.0, 1.0, -table_z), body=-1, width=0.0, length=0.0, cfg=tc, label="table")
            mu, lam = lame(w["E"], w["nu"])
            V = np.asarray(w["V"], np.float64)
            sb.add_soft_mesh(pos=wp.vec3(0, 0, 0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(*w.get("v0", (0, 0, 0))),
                             vertices=V.tolist(), indices=np.asarray(w["T"]).flatten().tolist(), density=float(w["rho"]),
                             k_mu=float(mu), k_lambda=float(lam), k_damp=float(w.get("damp", 0.0)),
                             particle_radius=particle_radius, color=w.get("color", (0.8, 0.6, 0.4)))
            for ti, t in enumerate(tools):
                body = sb.add_body(xform=wp.transform(wp.vec3(0, 0, 5.0 + ti), wp.quat_identity()), label=f"tool{ti}")
                rc = newton.ModelBuilder.ShapeConfig(); rc.mu = float(w["mu_tool"]) ** 2; rc.ke = contact_ke; rc.kd = contact_kd
                rc.has_shape_collision = False; rc.density = 1000.0
                if t["kind"] == "cylinder":
                    sb.add_shape_cylinder(body, radius=t["radius"], half_height=t["half_height"], cfg=rc, label=f"tool{ti}",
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
        m.soft_contact_ke = contact_ke; m.soft_contact_kd = contact_kd; m.soft_contact_mu = 1.0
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
