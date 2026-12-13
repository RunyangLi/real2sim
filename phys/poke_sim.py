"""Displacement-driven poke of a soft tet body in Newton (VBD).

Forward model for parameter identification:
  inputs : tet mesh (V, T), material (E, nu, density), fixed nodes, rod (radius, shape, length), rod tip path
  outputs: per-frame node positions, reaction force on the rod, convergence diagnostic

Conventions (checked against newton 1.8.0 source):
  * z is up, SI units. The rod is vertical (its length runs along +z above the tip).
  * VBD tets use the stable neo-Hookean energy with (k_mu, k_lambda) = Lame parameters.
  * Particle-shape contact uses an adaptive penalty, so the rod force is NOT ke * penetration.
    It is read here from nodal equilibrium instead: F_on_rod = sum over contact nodes of
    (elastic force + weight), computed in numpy from the node positions.
  * Only mesh vertices collide with the rod; the contact surface is offset by particle_radius,
    so the rod collider is shrunk by particle_radius.
  * add_soft_grid(fix_bottom=True) pins the y == 0 face, not z == 0; fixed nodes are set here by mass 0.
"""
import numpy as np
import warp as wp
import newton

wp.config.quiet = True


def lame(E, nu):
    return E / (2.0 * (1.0 + nu)), E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))


def grid_tets(nx, ny, nz, cell, origin=(0.0, 0.0, 0.0), keep=None):
    """Regular block split into 5 tets per cell (alternating parity so faces match).
    cell: scalar or (cx, cy, cz). keep: optional bool array (nz, ny, nx) of cells to keep."""
    c = np.broadcast_to(np.asarray(cell, float), (3,))
    xs, ys, zs = np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1)
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1).astype(float) * c + np.asarray(origin, float)
    gi = lambda x, y, z: (nx + 1) * (ny + 1) * z + (nx + 1) * y + x
    T = []
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                if keep is not None and not keep[z, y, x]:
                    continue
                v0, v1, v2, v3 = gi(x, y, z), gi(x + 1, y, z), gi(x + 1, y, z + 1), gi(x, y, z + 1)
                v4, v5, v6, v7 = gi(x, y + 1, z), gi(x + 1, y + 1, z), gi(x + 1, y + 1, z + 1), gi(x, y + 1, z + 1)
                if (x & 1) ^ (y & 1) ^ (z & 1):
                    T += [(v0, v1, v4, v3), (v2, v3, v6, v1), (v5, v4, v1, v6), (v7, v6, v3, v4), (v4, v1, v6, v3)]
                else:
                    T += [(v1, v2, v5, v0), (v3, v0, v7, v2), (v4, v7, v0, v5), (v6, v5, v2, v7), (v5, v2, v7, v0)]
    T = np.array(T, dtype=np.int64)
    if keep is not None:                                            # drop unused nodes
        used = np.unique(T); remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
        V, T = V[used], remap[T]
    d = V[T[:, 1:]] - V[T[:, :1]]
    neg = np.linalg.det(d) < 0
    T[neg] = T[neg][:, [0, 2, 1, 3]]
    return V, T


class TetElastic:
    """Numpy copy of the VBD stable neo-Hookean nodal forces (readout and convergence check)."""

    def __init__(self, V0, T):
        self.T = np.asarray(T)
        Dm = np.transpose(V0[self.T[:, 1:]] - V0[self.T[:, :1]], (0, 2, 1))  # columns = edges
        self.vol = np.linalg.det(Dm) / 6.0
        self.Dm_inv = np.linalg.inv(Dm)
        self.n = len(V0)

    def forces(self, x, mu, lam):
        Ds = np.transpose(x[self.T[:, 1:]] - x[self.T[:, :1]], (0, 2, 1))
        F = Ds @ self.Dm_inv
        J = np.linalg.det(F)
        lam_nh = lam + mu
        alpha = 1.0 + mu / lam_nh
        # cofactor matrix dJ/dF written out so it stays finite for flattened or inverted elements
        cof = np.empty_like(F)
        cof[:, :, 0] = np.cross(F[:, :, 1], F[:, :, 2]); cof[:, :, 1] = np.cross(F[:, :, 2], F[:, :, 0]); cof[:, :, 2] = np.cross(F[:, :, 0], F[:, :, 1])
        P = np.reshape(mu, (-1, 1, 1)) * F + (lam_nh * (J - alpha))[:, None, None] * cof
        H = -self.vol[:, None, None] * (P @ np.transpose(self.Dm_inv, (0, 2, 1)))  # columns: forces on v1..v3
        f = np.zeros((self.n, 3))
        for k in range(3):
            np.add.at(f, self.T[:, k + 1], H[:, :, k])
        np.add.at(f, self.T[:, 0], -H.sum(2))
        return f, J


def _seg_dist(x, a, b):
    """Distance from points x to the segment a-b."""
    ab = b - a
    t = np.clip(((x - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(x - (a + t[:, None] * ab), axis=1)


def simulate_poke(V, T, E, nu, rod_path, rod_radius, fixed, density=300.0, fps=30, substeps=10, iters=20,
                  settle_frames=10, k_damp=0.0, particle_radius=0.001, contact_ke=1.0e5, friction=0.5,
                  gravity=9.81, device="cpu", keep=None, rod_shape="sphere", rod_length=0.19, verbose=False, tet_scale=None, floor_mu=None):
    """rod_path: (K, 3) rod tip at each output frame [m] (sphere: its centre; cylinder/capsule: lowest point of the tip).
    fixed: bool mask of pinned nodes. Returns dict with x (K, n_keep, 3), x_settled, force (K, 3) on the rod read at the
    nodes near the rod, force_all (K, 3) summed over every free node, residual (K,), n_contact (K,), minJ (K,)."""
    V = np.asarray(V, float); T = np.asarray(T); rod_path = np.asarray(rod_path, float)
    mu, lam = lame(E, nu)
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -gravity))
    b.add_soft_mesh(pos=wp.vec3(0.0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0.0), vertices=V.tolist(),
                    indices=T.ravel().tolist(), density=density, k_mu=mu, k_lambda=lam, k_damp=k_damp,
                    particle_radius=particle_radius)
    for i in np.where(fixed)[0]:
        b.particle_mass[int(i)] = 0.0
    if tet_scale is not None:                                       # per-tet stiffness multiplier (e.g. a stiffer skin)
        tet_scale = np.asarray(tet_scale, float); assert len(b.tet_materials) == len(T)
        b.tet_materials = [(m[0] * c, m[1] * c, m[2]) for m, c in zip(b.tet_materials, tet_scale)]
        mu, lam = mu * tet_scale, lam * tet_scale
    rc = max(rod_radius - particle_radius, 1e-4)
    rod = b.add_body(xform=wp.transform(wp.vec3(*rod_path[0]), wp.quat_identity()), mass=1.0, is_kinematic=True, label="rod")
    cfg = newton.ModelBuilder.ShapeConfig(density=1000.0, mu=friction)
    hh = 0.5 * rod_length
    if rod_shape == "sphere":
        b.add_shape_sphere(rod, radius=rc, cfg=cfg); axis_top = 0.0
    elif rod_shape == "cylinder":                                   # flat end; end face (as felt by the nodes) at the tip
        b.add_shape_cylinder(rod, xform=wp.transform(wp.vec3(0.0, 0.0, hh + particle_radius), wp.quat_identity()), radius=rc, half_height=hh, cfg=cfg)
        axis_top = rod_length
    elif rod_shape == "capsule":                                    # round end; lowest point (as felt by the nodes) at the tip
        b.add_shape_capsule(rod, xform=wp.transform(wp.vec3(0.0, 0.0, hh + rod_radius), wp.quat_identity()), radius=rc, half_height=hh, cfg=cfg)
        axis_top = rod_length
    else:
        raise ValueError(rod_shape)
    ground = None
    if floor_mu is not None:                                        # table under the body: it can press and rub, not pull
        ground = b.add_ground_plane(height=-particle_radius, cfg=newton.ModelBuilder.ShapeConfig(mu=floor_mu))
    b.color()
    model = b.finalize(device=device)
    model.soft_contact_ke = contact_ke; model.soft_contact_kd = 0.0; model.soft_contact_mu = friction
    model.shape_material_ke.fill_(contact_ke); model.shape_material_kd.fill_(0.0); model.shape_material_mu.fill_(friction)
    if ground is not None:                                          # VBD uses sqrt(soft_contact_mu * shape mu) per shape
        model.soft_contact_mu = 1.0; smu = model.shape_material_mu.numpy(); smu[:] = friction**2; smu[ground] = floor_mu**2
        model.shape_material_mu.assign(smu)
    solver = newton.solvers.SolverVBD(model, iterations=iters, integrate_with_external_rigid_solver=True,
                                      rigid_body_particle_contact_buffer_size=2048 if floor_mu is None else 16384)
    pipe = newton.CollisionPipeline(model, soft_contact_gap=0.004)
    s0, s1 = model.state(), model.state(); control = model.control(); contacts = pipe.contacts()
    mass = model.particle_mass.numpy().astype(float)
    free = mass > 0
    el = TetElastic(V, T)
    w = np.zeros((len(V), 3)); w[:, 2] = -mass * gravity
    dt = 1.0 / fps / substeps
    up = np.array([0.0, 0.0, 1.0])

    def step(p, v):
        nonlocal s0, s1
        q = np.array([[p[0], p[1], p[2], 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        qd = np.array([[v[0], v[1], v[2], 0.0, 0.0, 0.0]], dtype=np.float32)
        for s in (s0, s1):
            s.body_q.assign(q); s.body_qd.assign(qd)
        s0.clear_forces(); pipe.collide(s0, contacts)
        solver.step(s0, s1, control, contacts, dt)
        s0, s1 = s1, s0

    for _ in range(settle_frames * substeps):                      # settle under gravity, rod parked at its start
        step(rod_path[0], np.zeros(3))
    x_settled = s0.particle_q.numpy().astype(float)
    keep = np.arange(len(V)) if keep is None else np.asarray(keep)
    K = len(rod_path)
    X = np.zeros((K, len(keep), 3)); Fr = np.zeros((K, 3)); Fa = np.zeros((K, 3)); res = np.zeros(K); nc = np.zeros(K, int); mj = np.zeros(K)
    prev = rod_path[0]
    for k in range(K):
        for j in range(substeps):
            a = (j + 1) / substeps
            step((1 - a) * prev + a * rod_path[k], (rod_path[k] - prev) * fps)
        prev = rod_path[k]
        x = s0.particle_q.numpy().astype(float)
        fel, J = el.forces(x, mu, lam)
        net = fel + w                                                # zero at free nodes with no contact (equilibrium)
        d = _seg_dist(x, rod_path[k], rod_path[k] + axis_top * up) if axis_top > 0 else np.linalg.norm(x - rod_path[k], axis=1)
        near = free & (d < rod_radius + 0.004)
        Fr[k] = net[near].sum(0); Fa[k] = net[free].sum(0)          # contact force on body = -net  ->  on rod = +net
        other = free & ~near & ((x[:, 2] > 0.003) if floor_mu is not None else True)
        res[k] = np.linalg.norm(net[other], axis=1).max() if other.any() else 0.0
        nc[k] = int((d < rod_radius + 1e-4)[free].sum()); mj[k] = J.min()
        X[k] = x[keep]
        if verbose:
            print(f"  frame {k:3d} tip z {1e3*rod_path[k,2]:7.1f} mm  F near {Fr[k].round(2)}  F all {Fa[k].round(2)}  res {res[k]:.1e}  contacts {nc[k]}  minJ {mj[k]:.2f}", flush=True)
    return dict(x=X, x_settled=x_settled[keep], force=Fr, force_all=Fa, residual=res, n_contact=nc, minJ=mj, mass=mass)


def poke_path(start, direction, travel, fps=30, speed=0.02, hold=0.2):
    """Straight push along `direction` by `travel` at `speed`, hold, then retract. Returns (K, 3) and travel (K,)."""
    d = np.asarray(direction, float); d /= np.linalg.norm(d)
    n1 = int(round(travel / speed * fps)); nh = int(round(hold * fps))
    s = np.concatenate([np.linspace(0, travel, n1 + 1)[1:], np.full(nh, travel), np.linspace(travel, 0, n1 + 1)[1:]])
    return np.asarray(start, float) + s[:, None] * d, s
