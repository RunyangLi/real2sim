"""Batch rendering of segments with Newton's SensorCamera: RGB, depth (16 bit), object mask, occluder mask.
One RenderScene holds W worlds (one segment each); every world has a table, the textured soft body,
the rod and the UR5e (MuJoCo Menagerie visual model, posed kinematically). Encoding: RGB H.264 (libx264), depth/masks FFV1 (lossless) via PyAV."""
import os, json, time, colorsys, numpy as np, warp as wp, newton
from newton.sensors import SensorCamera
import ur_kin as U

W_IMG = H_IMG = 512
FOV_DEG = 40.0
DEPTH_UNIT = 1e-4            # 16-bit depth unit [m] (0.1 mm) ; 0 = no hit
TABLE_RGB = (0.42, 0.42, 0.42)
SENTINEL_DEFORM = 0xFFFFFFFD
N_ARM = 7                    # UR5e bodies (base .. wrist_3) of the MuJoCo Menagerie model


def ur_asset_path():
    """UR5e model from MuJoCo Menagerie, fetched once with Newton's own asset downloader into ROOT/assets"""
    import glob
    from common import ROOT
    hit = sorted(glob.glob(f"{ROOT}/assets/mujoco_menagerie_universal_robots_ur5e_*/universal_robots_ur5e/ur5e.xml"))
    if hit:
        return hit[-1]
    from newton._src.utils.download_assets import download_git_folder, MENAGERIE_URL
    return str(download_git_folder(MENAGERIE_URL, "universal_robots_ur5e", cache_dir=f"{ROOT}/assets") / "ur5e.xml")


class ArmFK:
    """forward kinematics of the Menagerie UR5e (its joint angles = ur_kin's DH angles; flange agrees within 1.4 mm)"""
    def __init__(self):
        b = newton.ModelBuilder(); b.add_mjcf(ur_asset_path(), floating=False)
        self.m = b.finalize(device="cpu"); self.st = self.m.state()

    def poses(self, q, base):
        """(N_ARM,7) world poses of the arm bodies for joint angles q and base frame (4x4)"""
        self.m.joint_q.assign(np.asarray(q, np.float32)); newton.eval_fk(self.m, self.m.joint_q, self.m.joint_qd, self.st)
        bq = self.st.body_q.numpy().astype(np.float64); out = np.zeros((N_ARM, 7))
        Rb = base[:3, :3]; qb = _mat_quat(Rb)
        for i in range(N_ARM):
            out[i, :3] = Rb @ bq[i, :3] + base[:3, 3]; out[i, 3:] = _quat_mul(qb, bq[i, 3:])
        return out


def _mat_quat(R):
    w = np.sqrt(max(1e-12, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-3:
        return np.array([(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w])
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()


def _quat_mul(a, b):
    x1, y1, z1, w1 = a; x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def random_texture(rng, size=8):
    """solid saturated colour (user's choice: plain colours, no patterns); the table is neutral grey"""
    h = rng.uniform(0, 1); sat = rng.uniform(0.5, 0.95); val = rng.uniform(0.45, 0.95)
    c = np.array(colorsys.hsv_to_rgb(h, sat, val))
    return np.tile((c * 255).astype(np.uint8), (size, size, 1))


def box_uv(V, F):
    """unwelded triangle soup with box-projection UVs into a 3-column atlas"""
    P = V[F].reshape(-1, 3); n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); ax = np.abs(n).argmax(1)
    lo = V.min(0); ext = np.maximum(np.ptp(V, 0), 1e-6); uv = np.zeros((len(F), 3, 2))
    for k in range(3):
        s = ax == k; o = [i for i in range(3) if i != k]
        uv[s] = (V[F[s]][..., o] - lo[o]) / ext[o] * np.array([1 / 3, 1.0]) + np.array([k / 3, 0.0])
    return P, uv.reshape(-1, 2)


@wp.kernel
def k_convert(color: wp.array3d[wp.uint32], depth: wp.array3d[wp.float32], sidx: wp.array3d[wp.uint32], occ_lut: wp.array[wp.uint8],
              unit: float, rgb: wp.array4d[wp.uint8], d16: wp.array3d[wp.uint16], mobj: wp.array3d[wp.uint8], mocc: wp.array3d[wp.uint8]):
    v, y, x = wp.tid()
    c = color[v, y, x]
    rgb[v, y, x, 0] = wp.uint8(c & wp.uint32(255)); rgb[v, y, x, 1] = wp.uint8((c >> wp.uint32(8)) & wp.uint32(255)); rgb[v, y, x, 2] = wp.uint8((c >> wp.uint32(16)) & wp.uint32(255))
    d = depth[v, y, x]
    if d > 0.0:
        q = d / unit + 0.5
        if q > 65535.0:
            q = 65535.0
        d16[v, y, x] = wp.uint16(int(q))
    else:
        d16[v, y, x] = wp.uint16(0)
    s = sidx[v, y, x]
    mobj[v, y, x] = wp.uint8(0); mocc[v, y, x] = wp.uint8(0)
    if s == wp.uint32(0xFFFFFFFD):
        mobj[v, y, x] = wp.uint8(255)
    elif s < wp.uint32(occ_lut.shape[0]):
        if occ_lut[int(s)] != wp.uint8(0):
            mocc[v, y, x] = wp.uint8(255)


def camera_rig(center, radius, rng, avoid_az=None):
    """8 cameras: 6 around (60 deg apart, elevation 25 deg), 1 top (straight down, or 65 deg elevation opposite the arm), 1 low level; all look at center.
    avoid_az: azimuth of the robot base seen from the object -> the ring is turned so that the arm lies midway between two
    ring cameras (+-30 deg, jitter +-10 deg) instead of right behind or in front of one"""
    D = radius / np.sin(np.deg2rad(0.3 * FOV_DEG)); cams = []
    az0 = rng.uniform(0, 2 * np.pi) if avoid_az is None else avoid_az + np.pi / 6 + rng.uniform(-np.pi / 18, np.pi / 18)
    for k in range(6):
        az = az0 + k * np.pi / 3; el = np.deg2rad(25.0)
        cams.append(center + D * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]))
    if avoid_az is None:
        cams.append(center + np.array([0, 0, D]))
    else:   # "top" camera at 65 deg elevation on the side away from the arm: straight down it would look through the rod and wrist
        az, el = avoid_az + np.pi + rng.uniform(-np.pi / 18, np.pi / 18), np.deg2rad(65.0)
        cams.append(center + D * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]))
    az = az0 + np.pi / 6; cams.append(np.array([center[0] + D * np.cos(az), center[1] + D * np.sin(az), max(center[2], 0.02)]))
    out = []
    for i, e in enumerate(cams):
        from common import look_at
        tf, R = look_at(e, center, up=(0, 1.0, 0) if (i == 6 and avoid_az is None) else (0, 0, 1.0))
        out.append((tf, e, R))
    return out


def intrinsics():
    f = (W_IMG / 2) / np.tan(np.deg2rad(FOV_DEG) / 2)
    return dict(width=W_IMG, height=H_IMG, fx=f, fy=f, cx=W_IMG / 2, cy=H_IMG / 2, fov_y_deg=FOV_DEG)


class RenderScene:
    def __init__(self, V, T, Fsurf, textures, device="cuda:0", shadows=True):
        """V (nv,3) rest vertices, T tets, Fsurf surface triangles; textures: list (one per world)."""
        self.W = len(textures); self.device = device; b = newton.ModelBuilder()
        P, uv = box_uv(V, Fsurf)
        for w in range(self.W):
            sb = newton.ModelBuilder()
            cfg = newton.ModelBuilder.ShapeConfig(); cfg.has_shape_collision = False; cfg.has_particle_collision = False
            sb.add_shape_plane(body=-1, width=0.0, length=0.0, cfg=cfg, color=TABLE_RGB, label="table")
            sb.add_soft_mesh(pos=wp.vec3(0, 0, 0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0, 0, 0), vertices=V.tolist(),
                             indices=np.asarray(T).flatten().tolist(), density=100.0, k_mu=1e3, k_lambda=1e3, k_damp=0.0)
            sb.add_deformable_visual_mesh(P, np.arange(len(P)), kind="tetrahedron", volume=0, uvs=uv, texture=textures[w])
            rb = sb.add_body(xform=wp.transform(wp.vec3(0, 0, 5), wp.quat_identity()), label="rod")
            sb.add_shape_cylinder(rb, radius=U.ROD_R, half_height=U.ROD_LEN / 2, cfg=cfg, color=(0.75, 0.75, 0.78), label="rod")
            nb0 = sb.body_count
            sb.add_mjcf(ur_asset_path(), floating=False)          # UR5e visual model (kinematic: poses written per frame)
            assert sb.body_count - nb0 == N_ARM
            b.add_world(sb)
        self.model = m = b.finalize(device=device)
        self.state = m.state(); self.nv = len(V)
        labels = [str(l).split("/")[-1] for l in m.shape_label]
        occ = np.array([0 if l == "table" else 1 for l in labels], np.uint8)     # every non-table shape is rod or arm
        self.occ_lut = wp.array(occ, dtype=wp.uint8, device=device)
        self.shape_body = m.shape_body.numpy(); self.body_world = m.body_world.numpy()
        self.rod_body = np.array([self.shape_body[i] for i, l in enumerate(labels) if l == "rod"])
        bw = self.body_world
        self.link_body = np.stack([np.where(bw == w)[0] for w in range(self.W)])[:, 1:1 + N_ARM]   # body 0 of each world = rod
        assert all(self.shape_body[i] == self.rod_body[w] for w, i in enumerate([j for j, l in enumerate(labels) if l == "rod"]))
        self.cam = SensorCamera(m, deformable_surface_mode=SensorCamera.DeformableSurfaceMode.VISUAL_ONLY)
        self.cfg = SensorCamera.RenderConfig(); self.cfg.enable_textures = True; self.cfg.enable_shadows = shadows
        self.rays = SensorCamera.compute_camera_rays_pinhole(W_IMG, H_IMG, camera_fov=np.deg2rad(FOV_DEG), device=device)
        nv8 = 8
        self.color = self.cam.allocate_image_color(nv8, W_IMG, H_IMG); self.depth = self.cam.allocate_image_depth_forward(nv8, W_IMG, H_IMG)
        self.sidx = self.cam.allocate_image_shape_index(nv8, W_IMG, H_IMG)
        self.rgb = wp.zeros((nv8, H_IMG, W_IMG, 3), dtype=wp.uint8, device=device); self.d16 = wp.zeros((nv8, H_IMG, W_IMG), dtype=wp.uint16, device=device)
        self.mobj = wp.zeros((nv8, H_IMG, W_IMG), dtype=wp.uint8, device=device); self.mocc = wp.zeros((nv8, H_IMG, W_IMG), dtype=wp.uint8, device=device)

    def set_frame(self, Xw, rod7, link_poses):
        """Xw: list of (nv,3) per world; rod7: (W,7); link_poses: (W, N_ARM, 7) from ArmFK.poses"""
        q = np.concatenate([np.asarray(x, np.float32) for x in Xw]); self.state.particle_q.assign(q)
        bq = self.state.body_q.numpy(); bq[self.rod_body] = rod7; bq[self.link_body.ravel()] = link_poses.reshape(-1, 7)
        self.state.body_q.assign(bq)
        self.model.bvh_refit_shapes(self.state); self.model.bvh_refit_particles(self.state)

    def render_world(self, w, cam_tfs, light_dir, light_rgb, ambient):
        self.cam.create_default_light(enable_shadows=self.cfg.enable_shadows, direction=wp.vec3f(*light_dir), color=light_rgb)
        self.cam.set_ambient_light(ambient, tuple(0.35 * np.asarray(ambient)))
        tf = wp.array(cam_tfs, dtype=wp.transformf, device=self.device)
        widx = wp.array(np.full(8, w, np.int32), dtype=wp.int32, device=self.device)
        self.cam.update(self.state, tf, self.rays, color_image=self.color, forward_depth_image=self.depth, shape_index_image=self.sidx,
                        world_indices=widx, render_config=self.cfg)
        wp.launch(k_convert, dim=(8, H_IMG, W_IMG), inputs=[self.color, self.depth, self.sidx, self.occ_lut, DEPTH_UNIT, self.rgb, self.d16, self.mobj, self.mocc], device=self.device)
        out = (self.rgb.numpy(), self.d16.numpy(), self.mobj.numpy(), self.mocc.numpy())
        if not wp.get_device(self.device).is_cuda:      # on the CPU .numpy() aliases the buffers that the next call overwrites
            out = tuple(x.copy() for x in out)
        return out


class ViewWriter:
    """4 streams for one camera view: rgb.mp4 (H.264), depth.mkv (FFV1 gray16le), mask_obj.mkv, mask_occ.mkv (FFV1 gray)"""

    def __init__(self, d, fps, crf=20, threads=1):
        import av
        os.makedirs(d, exist_ok=True); self.c = []
        def mk(fn, codec, pix, opts):
            ct = av.open(os.path.join(d, fn), "w"); st = ct.add_stream(codec, rate=fps); st.width = W_IMG; st.height = H_IMG; st.pix_fmt = pix
            st.options = opts; st.thread_count = threads; self.c.append((ct, st))
        mk("rgb.mp4", "libx264", "yuv420p", {"crf": str(crf), "preset": "veryfast"})
        mk("depth.mkv", "ffv1", "gray16le", {"level": "3", "slices": "4", "g": "1"})
        mk("mask_obj.mkv", "ffv1", "gray", {"level": "3", "slices": "4", "g": "1"})
        mk("mask_occ.mkv", "ffv1", "gray", {"level": "3", "slices": "4", "g": "1"})

    def write(self, rgb, d16, mo, mc):
        import av
        frames = [av.VideoFrame.from_ndarray(rgb, format="rgb24"), av.VideoFrame.from_ndarray(d16, format="gray16le"),
                  av.VideoFrame.from_ndarray(mo, format="gray"), av.VideoFrame.from_ndarray(mc, format="gray")]
        for (ct, st), fr in zip(self.c, frames):
            for p in st.encode(fr):
                ct.mux(p)

    def close(self):
        for ct, st in self.c:
            for p in st.encode():
                ct.mux(p)
            ct.close()
