"""Poke of a soft body with Newton's implicit MPM solver.

Material: Hencky hyperelastic (Hooke's law on the logarithmic strain), no yielding, optional damping time.
The stick is a kinematic cylinder that follows the recorded tip path; its force is read from the collider impulses.
The body is a block of particles sampled once from a convex hull; a geometry scale only scales the particle
positions and volumes. The lowest particle layer is kinematic (mass 0), i.e. the base is pinned.
"""
import numpy as np
import warp as wp
import newton
from newton.solvers import SolverImplicitMPM
from scipy.spatial import Delaunay

wp.config.quiet = True


def sample_hull(hull, spacing):
    """Lattice particles inside a convex hull. Returns points, spacing (3,), surface mask, bottom-layer mask and, for the
    surface particles, the half-spacing offset from the particle centre out to the body surface."""
    lo, hi = hull.min(0), hull.max(0)
    n = np.maximum(np.round((hi - lo) / spacing).astype(int), 1); sp = (hi - lo) / n
    ax = [lo[i] + (np.arange(n[i]) + 0.5) * sp[i] for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    inside = (Delaunay(hull).find_simplex(G.reshape(-1, 3)) >= 0).reshape(G.shape[:3])
    p = np.pad(inside, 1)
    full = p[:-2, 1:-1, 1:-1] & p[2:, 1:-1, 1:-1] & p[1:-1, :-2, 1:-1] & p[1:-1, 2:, 1:-1] & p[1:-1, 1:-1, :-2] & p[1:-1, 1:-1, 2:]
    bottom = np.zeros_like(inside); bottom[:, :, 0] = True
    off = np.zeros(G.shape)
    for i in range(3):
        lo_s = [slice(1, -1)] * 3; hi_s = [slice(1, -1)] * 3; lo_s[i] = slice(0, -2); hi_s[i] = slice(2, None)
        off[..., i] = 0.5 * sp[i] * ((~p[tuple(hi_s)]).astype(float) - (~p[tuple(lo_s)]).astype(float))
    sm = inside & ~full
    return G[inside], sp, sm[inside], (bottom & inside)[inside], off[sm]


def simulate_poke_mpm(points, spacing, surf, bottom, E, nu, rod_path, rod_radius, mass, voxel=0.005, friction=0.5, damping=0.0,
                      fps=30, substeps=4, iters=100, tol=1e-5, settle_frames=2, gravity=9.81, device="cpu", rod_length=0.19,
                      solver="auto", sign=1.0, surf_offset=None, verbose=False, mass_scale=1.0, snap=(), config=None):
    """rod_path: (K, 3) lowest point of the stick tip at each frame [m]. Returns force (K, 3) on the stick (frame average)
    and surface (K, n_surf, 3) positions of the surface particles. mass_scale multiplies the particle mass and divides
    gravity (same weight, more inertia): the poke is quasi-static, and heavier particles let the solver converge faster."""
    points = np.asarray(points, float); rod_path = np.asarray(rod_path, float); n = len(points)
    r = 0.5 * float(np.prod(spacing)) ** (1.0 / 3.0)                       # the solver takes particle volume as 8 r^3
    b = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(b)
    b.add_particles(pos=points.tolist(), vel=np.zeros((n, 3)).tolist(), mass=[mass * mass_scale / n] * n, radius=[r] * n)
    rod = b.add_body(is_kinematic=True, label="rod")
    hh = 0.5 * rod_length
    b.add_shape_cylinder(rod, xform=wp.transform(wp.vec3(0.0, 0.0, hh), wp.quat_identity()), radius=rod_radius, half_height=hh,
                         cfg=newton.ModelBuilder.ShapeConfig(density=0.0, mu=friction))
    model = b.finalize(device=device)
    model.set_gravity((0.0, 0.0, -gravity / mass_scale))
    mpm = model.mpm
    mpm.young_modulus.fill_(E); mpm.poisson_ratio.fill_(nu); mpm.damping.fill_(damping); mpm.tensile_yield_ratio.fill_(1.0)
    fixed = wp.array(np.flatnonzero(bottom), dtype=int, device=model.device)
    model.particle_mass[fixed].fill_(0.0)
    cfg = SolverImplicitMPM.Config()
    cfg.voxel_size = voxel; cfg.max_iterations = iters; cfg.tolerance = tol; cfg.solver = solver
    cfg.strain_basis = "P1d"; cfg.velocity_basis = "Q1"; cfg.integration_scheme = "pic"
    cfg.carry_residual_strain = "unconverged"; cfg.warmstart_mode = "particles"
    for key, val in (config or {}).items():
        setattr(cfg, key, val)
    s = SolverImplicitMPM(model, cfg)
    state = model.state()
    dt = 1.0 / fps / substeps
    sidx = np.flatnonzero(surf)

    def pose(p, v):
        state.body_q.assign(np.array([[p[0], p[1], p[2], 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
        state.body_qd.assign(np.array([[v[0], v[1], v[2], 0.0, 0.0, 0.0]], dtype=np.float32))

    def rod_force():
        imp, _, col = s.collect_collider_impulses(state)
        ids = col.numpy()
        if len(ids) == 0:
            return np.zeros(3)
        body = s.collider_body_index.numpy()[np.maximum(ids, 0)]
        on = (ids >= 0) & (body == rod)
        return sign * imp.numpy()[on].sum(0) / dt

    pose(rod_path[0], np.zeros(3))
    for _ in range(settle_frames * substeps):
        s.step(state, state, None, None, dt)
    Q = {}
    K = len(rod_path); F = np.zeros((K, 3)); S = np.zeros((K, len(sidx), 3)); prev = rod_path[0]
    for k in range(K):
        v = (rod_path[k] - prev) * fps
        for j in range(substeps):
            pose(prev + (rod_path[k] - prev) * (j / substeps), v)          # pose at the start of the step, moved by its velocity
            s.step(state, state, None, None, dt)
            F[k] += rod_force() / substeps
        prev = rod_path[k]
        S[k] = state.particle_q.numpy()[sidx] + (0.0 if surf_offset is None else surf_offset)
        if k in snap:
            Q[k] = state.particle_q.numpy().copy()
        if verbose:
            print(f"  frame {k:3d} tip z {1e3*rod_path[k,2]:7.1f} mm  F {F[k].round(2)}  top {1e3*S[k][:,2].max():.1f} mm", flush=True)
    return dict(force=F, surface=S, snap=Q)
