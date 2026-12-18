"""Stage 1 probes: contact-force readout vs momentum balance, 32 worlds, batch camera speed."""
import sys, time, json, numpy as np, warp as wp, newton, trimesh
from newton.solvers import SolverVBD, SolverBase
from newton.sensors import SensorCamera
from common import *

dev = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
NW = int(sys.argv[2]) if len(sys.argv) > 2 else 32
ITERS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "10,40").split(",")]
RES = int(sys.argv[4]) if len(sys.argv) > 4 else 512
EDGE = float(sys.argv[5]) if len(sys.argv) > 5 else 0.012
out = {}
a = 0.155
box = trimesh.creation.box(extents=[a, a, a])
t0 = time.time(); V, T = tetwild(box.vertices, box.faces, edge_length_abs=EDGE)
V = V - (V.max(0) + V.min(0)) / 2; V[:, 2] += a / 2
out["mesh"] = dict(nv=len(V), nt=len(T), secs=round(time.time() - t0, 1))
print("mesh", out["mesh"], flush=True)
Es = np.exp(np.linspace(np.log(2e3), np.log(5e5), NW)); nu = 0.3; rho = 40.0
ROD_R, ROD_HH = 0.010, 0.096


def build(NW):
    b = newton.ModelBuilder()
    for w in range(NW):
        sb = newton.ModelBuilder()
        tc = newton.ModelBuilder.ShapeConfig(); tc.mu = 0.5 ** 2; tc.ke = 2e4; tc.kd = 0.0
        sb.add_shape_plane(body=-1, width=0.0, length=0.0, cfg=tc, label="table")
        mu, lam = lame(Es[w], nu)
        sb.add_soft_mesh(pos=wp.vec3(0, 0, 0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0, 0, 0),
                         vertices=V.tolist(), indices=T.flatten().tolist(), density=rho, k_mu=mu, k_lambda=lam,
                         k_damp=0.0, particle_radius=0.001)
        body = sb.add_body(xform=wp.transform(wp.vec3(0, 0, a + 0.02 + ROD_HH), wp.quat_identity()), label="rod")
        rc = newton.ModelBuilder.ShapeConfig(); rc.mu = 0.3 ** 2; rc.ke = 2e4; rc.kd = 0.0; rc.has_shape_collision = False
        sb.add_shape_cylinder(body, radius=ROD_R, half_height=ROD_HH, cfg=rc, label="rod")
        b.add_world(sb)
    b.color()
    m = b.finalize(device=dev)
    m.soft_contact_ke = 2e4; m.soft_contact_kd = 0.0; m.soft_contact_mu = 1.0
    return m


m = build(NW)
print("model", m.world_count, m.particle_count, m.tet_count, m.shape_count, flush=True)
pw = m.particle_world.numpy(); pm = m.particle_mass.numpy(); shape_body = m.shape_body.numpy()
table_shapes = np.arange(0, m.shape_count, 2); rod_shapes = np.arange(1, m.shape_count, 2)
Mw = np.bincount(pw, pm, NW)
fps, sub = 30, 10; dt = 1.0 / fps / sub
for it in ITERS:
    cp = newton.CollisionPipeline(m, soft_contact_gap=0.004); contacts = cp.contacts()
    solver = SolverVBD(m, iterations=it, integrate_with_external_rigid_solver=True)
    obs = solver.observables({SolverBase.ObservableKind.CONTACT_F}, contacts=contacts)
    s0, s1, ctl = m.state(), m.state(), m.control()
    q0 = s0.body_q.numpy().copy()
    vrod = 0.02; z0 = a + 0.005 + ROD_HH
    def rodq(t):
        q = q0.copy(); q[:, 2] = z0 - vrod * max(0.0, t - 0.3); return q
    qd = np.zeros((m.body_count, 6), np.float32)
    rows = []; tw = time.time(); nsteps = 0
    P_prev = np.zeros((NW, 3)); stop = np.zeros(NW, bool)
    for f in range(int(2.0 * fps)):
        Fr = np.zeros((NW, 3)); Ft = np.zeros((NW, 3))
        for k in range(sub):
            t = (f * sub + k) * dt
            s0.body_q.assign(rodq(t)); s1.body_q.assign(rodq(t + dt))
            qd[:, 2] = -vrod if t > 0.3 else 0.0; s0.body_qd.assign(qd); s1.body_qd.assign(qd)
            cp.collide(s0, contacts); solver.step(s0, s1, ctl, contacts, dt, observables=obs); nsteps += 1
            s0, s1 = s1, s0
            n = int(contacts.soft_contact_count.numpy()[0]); R = contacts.rigid_contact_max
            F = -obs.contact_f.numpy()[R:R + n, :3]; sh = contacts.soft_contact_shape.numpy()[:n]
            sw = sh // 2
            isrod = (sh % 2) == 1
            np.add.at(Fr, sw[isrod], F[isrod] / sub); np.add.at(Ft, sw[~isrod], F[~isrod] / sub)
        v = s0.particle_qd.numpy(); P = np.zeros((NW, 3)); np.add.at(P, pw, pm[:, None] * v)
        dPdt = (P - P_prev) * fps; P_prev = P
        grav = np.stack([np.zeros(NW), np.zeros(NW), -Mw * G], 1)
        resid = dPdt - (Fr + Ft + grav)
        rows.append(dict(f=f, Frz=Fr[:, 2].tolist(), Ftz=Ft[:, 2].tolist(), dPz=dPdt[:, 2].tolist(), res=np.linalg.norm(resid, axis=1).tolist()))
    wall = time.time() - tw
    Frz = np.array([r["Frz"] for r in rows]); res = np.array([r["res"] for r in rows]); Ftz = np.array([r["Ftz"] for r in rows])
    wsel = [0, NW // 2, NW - 1]
    summ = dict(iters=it, wall_s=round(wall, 2), step_ms=round(1000 * wall / nsteps, 2),
                final_Frz=[round(Frz[-1, w], 3) for w in wsel], final_Ftz=[round(Ftz[-1, w], 3) for w in wsel],
                weight=[round(Mw[w] * G, 3) for w in wsel],
                rel_res_last10=[round(float(res[-10:, w].mean() / max(1e-6, Frz[-10:, w].__abs__().mean() + Mw[w] * G)), 4) for w in wsel],
                rest_table_over_weight=[round(float(-Ftz[8, w] / (Mw[w] * G)), 3) for w in wsel], E=[float(Es[w]) for w in wsel])
    out[f"it{it}"] = summ; print(summ, flush=True)
    np.savez(f"{ROOT}/logs/s1_probe_it{it}.npz", Frz=Frz, Ftz=Ftz, res=res, E=Es, M=Mw)

# rendering speed
cam = SensorCamera(m); cam.create_default_light()
NV = 8; W = H = RES
rays = SensorCamera.compute_camera_rays_pinhole(W, H, camera_fov=np.deg2rad(40.0), device=dev)
views = []
for w in range(NW):
    for c in range(NV):
        if c < 6:
            ang = np.deg2rad(60 * c); el = np.deg2rad(25); r = 0.7
            eye = (r * np.cos(el) * np.cos(ang), r * np.cos(el) * np.sin(ang), a / 2 + r * np.sin(el))
        elif c == 6:
            eye = (0.001, 0.0, a / 2 + 0.7)
        else:
            eye = (0.7, 0.3, a / 2 + 0.02)
        views.append(look_at(eye, (0, 0, a / 2))[0])
tf = wp.array(views, dtype=wp.transformf, device=dev)
widx = wp.array(np.repeat(np.arange(NW), NV).astype(np.int32), device=dev)
color = cam.allocate_image_color(NW * NV, W, H); depth = cam.allocate_image_depth(NW * NV, W, H); sidx = cam.allocate_image_shape_index(NW * NV, W, H)
state = s0
for rep in range(2):
    wp.synchronize(); t0 = time.time()
    for k in range(5):
        m.bvh_refit_shapes(state) if hasattr(m, "bvh_refit_shapes") else None
        m.bvh_refit_particles(state) if hasattr(m, "bvh_refit_particles") else None
        cam.update(state, tf, rays, color_image=color, depth_image=depth, shape_index_image=sidx, world_indices=widx)
    wp.synchronize(); t_r = (time.time() - t0) / 5
    t0 = time.time(); c = color.numpy(); d = depth.numpy(); s = sidx.numpy(); t_h = time.time() - t0
out["render"] = dict(views=NW * NV, res=RES, render_s_per_frame=round(t_r, 4), imgs_per_s_render=round(NW * NV / t_r, 1),
                     d2h_s=round(t_h, 4), imgs_per_s_incl_d2h=round(NW * NV / (t_r + t_h), 1))
print(out["render"], flush=True)
import imageio
cc = c.view(np.uint8).reshape(NW * NV, H, W, 4)[:NV, :, :, :3]
imageio.imwrite(f"{ROOT}/logs/s1_probe_views.png", np.concatenate([np.concatenate(cc[:4], 1), np.concatenate(cc[4:8], 1)], 0))
ss = s[:NV]; print("shape_index uniq", {int(k): int(v) for k, v in zip(*np.unique(ss, return_counts=True))})
json.dump(out, open(f"{ROOT}/logs/s1_probe.json", "w"), indent=1)
print("S1_PROBE_DONE")
