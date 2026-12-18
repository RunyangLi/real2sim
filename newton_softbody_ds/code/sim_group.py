"""Simulate one material group (shape x interaction): pilot with the median material, replay for all materials,
automatic checks, one retry with new seeds for rejected segments, write sim.h5 + config.yaml per segment."""
import os, sys, json, time, hashlib, numpy as np, warp as wp
from common import *
from sim_core import Group
import interact as IA, ur_kin as U, plan as PL

CODE_DIR = os.path.dirname(os.path.abspath(__file__))


def code_version():
    h = hashlib.md5()
    for f in sorted(os.listdir(CODE_DIR)):
        if f.endswith(".py"):
            h.update(open(os.path.join(CODE_DIR, f), "rb").read())
    return h.hexdigest()[:12]


def load_shape(sid):
    z = np.load(f"{ROOT}/shapes/{sid}/tetmesh.npz"); V = z["V"].copy(); V[:, 2] += -V[:, 2].min() + IA.PR
    return V, z["T"], z["F"]


def quat_rotate(q, v):
    x, y, z, w = q; u = np.array([x, y, z]); return v + 2 * np.cross(u, np.cross(u, v) + w * v)


# ------------------------------------------------------------------ checks
def winding_number(P, V, F):
    a = V[F[:, 0]] - P; b = V[F[:, 1]] - P; c = V[F[:, 2]] - P
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    den = la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la + np.einsum("ij,ij->i", c, a) * lb
    return float(np.arctan2(det, den).sum() / (2 * np.pi))


def check_world(X, V0, T, rod7, PRr, tol_table=0.002, tol_tool=0.002, R_out=1.0, Fsurf=None):
    """X (nf, nv, 3). returns (ok, reason)"""
    if not np.isfinite(X).all():
        return False, "nan"
    a = X[:, T[:, 1]] - X[:, T[:, 0]]; b = X[:, T[:, 2]] - X[:, T[:, 0]]; c = X[:, T[:, 3]] - X[:, T[:, 0]]
    vol = np.einsum("fij,fij->fi", np.cross(a, b), c)
    if (vol <= 0).any():
        return False, f"inverted_element(frame {int(np.where((vol <= 0).any(1))[0][0])})"
    if X[..., 2].min() < -tol_table:
        return False, f"table_penetration({-X[..., 2].min():.4f}m)"
    cen = X.mean(1)
    if np.abs(cen[:, :2]).max() > R_out or cen[:, 2].max() > V0[:, 2].max() + 2.5:
        return False, "flew_out"
    if rod7 is not None:   # vertices inside the rod cylinder (radius ROD_R, length ROD_LEN) deeper than tol
        for f in range(X.shape[0]):
            p, q = rod7[f, :3], rod7[f, 3:]; ax = quat_rotate(q, np.array([0, 0, 1.0]))
            r = X[f] - p; s = r @ ax; inside_len = np.abs(s) < U.ROD_LEN / 2 - tol_tool
            rad = np.linalg.norm(r - s[:, None] * ax, axis=1)
            depth = np.minimum(U.ROD_R - rad, U.ROD_LEN / 2 - np.abs(s))
            if (inside_len & (depth > tol_tool)).any():
                return False, f"tool_penetration(frame {f}, {depth[inside_len].max():.4f}m)"
            # rod end pushed through the surface between vertices: a point tol_tool behind the rod end lies inside the object
            if Fsurf is not None and winding_number(p + ax * (U.ROD_LEN / 2 - tol_tool), X[f], Fsurf) > 0.5:
                return False, f"rod_inside_object(frame {f})"
    return True, ""


# ------------------------------------------------------------------ settings (stage-2 outcome)
SIM = dict(poke=dict(fps=PL.POKE_FPS, S=192, I=40), drop=dict(fps=PL.DROP_FPS, S_low=20, S_high=160, I=40),
           contact_ke=2e4, contact_kd=0.0, particle_radius=IA.PR, contact_r=IA.PR, contact_ke_scale=50.0, contact_ke_min=1e3, contact_ke_max=5e5, soft_contact_gap=0.005, nu_max=0.45, t_min=5.0, t_max=6.0)


def seed_of(*keys):
    return int(hashlib.sha256("/".join(map(str, keys)).encode()).hexdigest()[:8], 16)


def rod_tools():
    """collision geometry of the rod: the real rod (radius ROD_R, length ROD_LEN) shrunk by (contact_r - PR) on its side and tip,
    because every particle contacts it with radius contact_r; the particle centres therefore stop PR outside the real rod surface"""
    e = SIM["contact_r"] - IA.PR
    return [dict(kind="cylinder", radius=U.ROD_R - e, half_height=U.ROD_LEN / 2 - e / 2, offset=-e / 2, color=(0.75, 0.75, 0.78))]


def contact_ke_for(E, h):
    """per-material contact penalty: scale * E * h (h = mean surface edge length), clipped. A fixed penalty is either too stiff
    for very soft materials (a single corner vertex is driven into its tets on impact -> inverted elements) or too soft for
    stiff ones (the rod sinks between vertices)."""
    return float(np.clip(SIM["contact_ke_scale"] * E * h, SIM["contact_ke_min"], SIM["contact_ke_max"]))


def mean_edge(V, F):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); return float(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1).mean())


def to_worlds(V, T, mats, v0=(0.0, 0.0, 0.0)):
    from common import surface_tris
    h = mean_edge(V, surface_tris(T))
    return [dict(V=V, T=T, E=m["E"], nu=m["nu"], rho=m["rho"], damp=m["k_damp"], mu_table=m["mu_table"], mu_tool=m["mu_tool"], v0=v0,
                 ke=contact_ke_for(m["E"], h)) for m in mats]


def make_group(V, T, mats, tools, v0=(0.0, 0.0, 0.0), gap=None):
    s = SIM
    # particles contact with radius contact_r (> vertex spacing gap closure: the rod cannot slip between surface vertices);
    # table plane and rod are offset by (contact_r - PR) so that vertices rest PR above the real table / rod surface as before
    return Group(to_worlds(V, T, mats, v0), tools, device=os.environ.get("NSD_DEV", "cuda:0"), iterations=SIM["poke"]["I"] if tools else SIM["drop"]["I"],
                 particle_radius=s["contact_r"], table_z=-(s["contact_r"] - IA.PR), contact_ke=s["contact_ke"], contact_kd=s["contact_kd"],
                 soft_contact_gap=gap or s["soft_contact_gap"])


# ------------------------------------------------------------------ poke pilot (closed loop on the median material)
def poke_pilot(V, T, med, contact, d, v, targets, depth_cap):
    P = SIM["poke"]; fps, S = P["fps"], P["S"]; per = S * fps // 120; dts = 1.0 / 120
    nmax = int(SIM["t_max"] * fps); g = make_group(V, T, [med], rod_tools())
    ctl = IA.PokeController(contact, d, v=v, targets=targets, depth_cap=depth_cap, t_max=SIM["t_max"])
    st = dict(t_done=None)

    def poses(s0, vel):
        Pp = np.zeros((per + 1, 1, 1, 7)); Vv = np.zeros((per + 1, 1, 1, 6))
        for j in range(per + 1):
            s = max(ctl.s0, s0 + vel * dts * j / per); Pp[j, 0, 0] = IA.rod_pose7(ctl.tip(s), d); Vv[j, 0, 0, :3] = d * vel
        return Pp, Vv

    def cb(i, Fs):
        if i < 0:
            return poses(ctl.s, 0.0)
        t = (i + 1) * dts
        vel = ctl.advance(t, dts, float(Fs[0, 1] @ d))
        # time budget: turn round early if the rod could not be back at the standoff before t_max - 0.1 s,
        # and do not start another poke with less than 0.6 s left (logged as time_limited)
        if ctl.phase == "in" and t + (ctl.s - ctl.s0) / v + 2 * dts >= SIM["t_max"] - 0.1:
            if ctl.s > ctl.s0 + 1e-6:
                ctl.log.append(dict(poke=ctl.k, target=ctl.targets[ctl.k], t_turn=t, depth=ctl.s, force=float(Fs[0, 1] @ d), capped=False, time_limited=True))
                ctl.phase = "out"; ctl.vel = -v; vel = -v
            else:
                ctl.phase = "done"; ctl.vel = 0.0; vel = 0.0
        if ctl.phase == "in" and ctl.s <= ctl.s0 + 1e-9 and t >= SIM["t_max"] - 0.6:
            ctl.phase = "done"; ctl.vel = 0.0; vel = 0.0
        if ctl.phase == "done" and st["t_done"] is None:
            st["t_done"] = t
        if st["t_done"] is not None and t >= max(SIM["t_min"], st["t_done"] + 0.2) - 1e-9 and (i + 1) % (120 // fps) == 0:
            return None
        return poses(ctl.s, vel)
    out = g.run_pilot(fps, nmax, S, cb)
    return out, ctl.log, g


# ------------------------------------------------------------------ arm trajectory (IK per frame)
def arm_trajectory(rod7, d, contact, rng, obj_pts, vertical):
    B = U.base_for_approach(contact, d, IA.STANDOFF, rng, vertical=vertical)

    def avoid(q):
        dm, zm = U.arm_clearance(q, B, obj_pts); return 10 * max(0, 0.03 - dm) + 10 * max(0, 0.02 - zm)
    tip0 = rod7[0, :3] + quat_rotate(rod7[0, 3:], np.array([0, 0, 1.0])) * U.ROD_LEN / 2
    q0, pen = U.ik_multi(tip0, d, B, [U.seed_for(contact, d, B)], rng, avoid=avoid)
    if q0 is None:
        return None, None, "ik_failed"
    Q = [q0]
    for f in range(1, len(rod7)):
        tip = rod7[f, :3] + quat_rotate(rod7[f, 3:], np.array([0, 0, 1.0])) * U.ROD_LEN / 2
        q, ok = U.ik(tip, d, B, Q[-1])
        if not ok:
            return None, None, "ik_track_failed"
        Q.append(q)
    return np.array(Q), B, ("clearance" if pen > 0 else "")


def parked_arm(rng, obj_pts):
    """drops: the arm is parked in HOME with its base 1.3-1.6 m from the object (outside the camera rig), reaching away"""
    for _ in range(100):
        az = rng.uniform(0, 2 * np.pi); r = rng.uniform(1.3, 1.6)
        p = np.array([r * np.cos(az), r * np.sin(az), 0.0]); yaw = az + rng.uniform(-0.5, 0.5)   # arm reaches away from the object
        B = np.eye(4); c, s = np.cos(yaw), np.sin(yaw); B[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; B[:3, 3] = p
        q = U.HOME.copy(); tip, z, _ = U.rod_pose(q, B)
        dm, zm = U.arm_clearance(q, B, obj_pts)
        if dm > 0.15 and zm > 0.02 and np.linalg.norm(tip[:2]) > 0.3:
            return q, B, IA.rod_pose7(tip, z)
    raise RuntimeError("no parking pose")


# ------------------------------------------------------------------ outputs
def _np_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    raise TypeError(type(o))


def plain(o):
    return json.loads(json.dumps(o, default=_np_default))


def write_segment(d, rest, X, times, mat, mat_index, rod7, rod_vel, Q, B, F, Tq_center, poke_log, meta, cfg):
    import h5py, yaml
    os.makedirs(d, exist_ok=True); tmp = os.path.join(d, "sim.h5.tmp")
    V0, T, Fs = rest
    tip = rod7[:, :3] + np.array([quat_rotate(q, np.array([0, 0, 1.0])) for q in rod7[:, 3:]]) * U.ROD_LEN / 2
    nfs = F.shape[0]; fps = meta["fps"]; spf = 120 // fps
    # force samples are averages over 1/120 s windows; rod tip at the window end frame (nearest) for the torque transfer
    fidx = np.minimum((np.arange(nfs) + 1) // spf, len(rod7) - 1)
    F_rod = -F[:, 1]                                  # force ON THE ROD exerted by the object
    F_tab = F[:, 0]                                   # force ON THE OBJECT exerted by the table
    centre = rod7[fidx, :3]; tau_tip = Tq_center + np.cross(centre - tip[fidx], F_rod)
    with h5py.File(tmp, "w") as h:
        kw = dict(compression="gzip", compression_opts=4, shuffle=True)
        g = h.create_group("rest"); g.create_dataset("vertices", data=V0, **kw); g.create_dataset("tets", data=T.astype(np.int32), **kw)
        g.create_dataset("surface_tris", data=Fs.astype(np.int32), **kw)
        g = h.create_group("frames"); g.create_dataset("time", data=times)
        g.create_dataset("positions", data=X.astype(np.float32), chunks=(1,) + X.shape[1:], **kw)
        g = h.create_group("material")
        for k in ("E", "nu", "rho", "k_damp", "mu_table", "mu_tool"):
            g.attrs[k] = float(mat[k])
        mu, lam = lame(mat["E"], mat["nu"]); g.attrs["k_mu"] = mu; g.attrs["k_lambda"] = lam; g.attrs["perturbed_from"] = int(mat.get("perturbed_from", -1))
        g = h.create_group("table"); g.attrs["height"] = 0.0; g.attrs["normal"] = [0.0, 0.0, 1.0]
        g = h.create_group("tool")
        g.create_dataset("rod_pose", data=rod7.astype(np.float64)); g.create_dataset("rod_velocity", data=rod_vel.astype(np.float64))
        g.create_dataset("rod_tip", data=tip); g.create_dataset("ur_joints", data=Q.astype(np.float64)); g.create_dataset("ur_base", data=B)
        g.attrs["rod_length"] = U.ROD_LEN; g.attrs["rod_radius"] = U.ROD_R; g.attrs["ur_model"] = "UR5e (standard DH)"
        g = h.create_group("forces"); g.attrs["rate_hz"] = 120.0
        g.create_dataset("time", data=(np.arange(nfs) + 0.5) / 120.0)
        g.create_dataset("rod_force", data=F_rod); g.create_dataset("rod_torque_about_tip", data=tau_tip); g.create_dataset("table_force", data=F_tab)
        for k, v in meta.items():
            h.attrs[k] = v if not isinstance(v, (dict, list, tuple)) else json.dumps(v, default=_np_default)
        h.attrs["material_index"] = mat_index; h.attrs["poke_log"] = json.dumps(poke_log, default=_np_default)
    os.replace(tmp, os.path.join(d, "sim.h5"))
    yaml.safe_dump(plain(cfg), open(os.path.join(d, "config.yaml"), "w"), sort_keys=False, allow_unicode=True)


def interaction_spec(gid, kind, split):
    """deterministic parameters of an interaction (from the group id)"""
    rng = np.random.default_rng(seed_of("inter", gid))
    if kind == "drop":
        iid = gid.split("/")[-1]
        return dict(kind="drop", height=PL.DROP_H[int(iid[1]) % 4], rot_seed=int(rng.integers(1 << 30)))
    test3 = split == "test3"
    n = 1   # one poke per segment (changed from 2-3 at the user's request, 2026-12-16)
    targets = [PL.TARGET_TEST3] * n if test3 else [float(x) for x in rng.choice(PL.TARGETS, n)]
    return dict(kind=kind, v=float(rng.uniform(0.01, 0.05)), targets=targets,
                az_range=(list(PL.HOLDOUT_AZ) if test3 else [0.0, 2 * np.pi]), exclude=(None if test3 else list(PL.HOLDOUT_AZ)), seed=int(rng.integers(1 << 30)))


def run_group(grp, mats, out_root, retry_seed=0, log=print, cache_dir=None):
    """simulate one group grp (plan entry) for the materials mats; returns dict(status, failed=[(slot, reason)], segments, wall)"""
    t0 = time.time(); sid, iid, split = grp["shape"], grp["interaction"], grp["split"]; V, T, Fsurf = load_shape(sid)
    h_edge = mean_edge(V, Fsurf)
    spec = interaction_spec(grp["id"], grp["kind"], split)
    if spec["kind"] == "drop":
        spec["rot_seed"] += 7919 * retry_seed
    rng = np.random.default_rng(spec.get("seed", spec.get("rot_seed", 0)) + 7919 * retry_seed)
    W = len(mats); fps = SIM["poke"]["fps"] if spec["kind"] != "drop" else SIM["drop"]["fps"]
    meta = dict(shape_id=sid, interaction_id=iid, interaction_kind=spec["kind"], group_id=grp["id"], split=split, fps=fps, interaction=spec,
                code_version=code_version(), retry_seed=retry_seed)
    cfg_base = dict(solver="newton.solvers.SolverVBD", newton_version=__import__("newton").__version__, warp_version=wp.__version__,
                    code_version=code_version(), contact_ke=SIM["contact_ke"], contact_kd=SIM["contact_kd"], particle_radius=SIM["particle_radius"],
                    soft_contact_gap=SIM["soft_contact_gap"], full_surface_contact=False, gravity=[0, 0, -G], seeds=dict(interaction=spec, retry=retry_seed))
    if spec["kind"] == "drop":
        Rm = __import__("trimesh").transformations.random_rotation_matrix(np.random.default_rng(spec["rot_seed"]).random(3))[:3, :3]
        c = (V.max(0) + V.min(0)) / 2; Vr = (V - c) @ Rm.T; Vr[:, 2] += -Vr[:, 2].min() + spec["height"] + IA.PR
        nfr_total = int(round(1.0 * fps)); f0, t0f = freefall_split(Vr[:, 2].min(), fps, nfr_total, pr=IA.PR)
        Vs = Vr.copy(); Vs[:, 2] -= 0.5 * G * t0f ** 2
        D = SIM["drop"]; dt_hi = 1.0 / fps / D["S_high"]
        g = make_group(Vs, T, mats, [], v0=(0.0, 0.0, -G * t0f), gap=max(SIM["soft_contact_gap"], 1.5 * 6.5 * dt_hi))
        out = g.run_graph_adaptive(fps, nfr_total - f0, D["S_low"], D["S_high"])
        pre = np.stack([np.tile(Vr, (W, 1)) + np.array([0, 0, -0.5 * G * (k / fps) ** 2]) for k in range(f0)]).astype(np.float32) if f0 else np.zeros((0, W * len(V), 3), np.float32)
        Xall = np.concatenate([pre, out["X"]], 0); ns = f0 * (120 // fps)
        Fall = np.concatenate([np.zeros((ns, W, 2, 3)), out["F"]], 0); Tall = np.zeros((Fall.shape[0], W, 3))
        q_arm, B_arm, rod_static = parked_arm(rng, Vr)
        nf = Xall.shape[0]; rod7 = np.tile(rod_static, (nf, 1)); rod_vel = np.zeros((nf, 6)); Q = np.tile(q_arm, (nf, 1)); poke_log = []
        cfg_base.update(substeps_per_frame=dict(free_flight=D["S_low"], near_contact=D["S_high"]), iterations=D["I"], fps=fps,
                        analytic_free_fall_frames=int(f0), substep_rates=out["rates"].tolist())
        rest_sim = Vr
    else:
        vertical = spec["kind"] == "poke_v"
        cache = os.path.join(cache_dir, "pilot.npz") if cache_dir else None
        S = SIM["poke"]["S"]
        if cache and os.path.exists(cache):
            z = np.load(cache, allow_pickle=True)
            PT, VT, nfr, contact, d, cap, Q, B_arm = z["PT"], z["VT"], int(z["nfr"]), z["contact"], z["d"], float(z["cap"]), z["Q"], z["B"]
            poke_log = json.loads(str(z["poke_log"])); med = json.loads(str(z["med"])); pil = dict(wall=0.0)
            rod7 = PT[::S, 0, 0]; rod_vel = VT[::S, 0, 0]; attempt = -1
        else:
            attempt = 0
        for attempt in range(attempt, 20):
            if attempt < 0:
                break
            if vertical:
                contact, d = IA.pick_vertical(V, Fsurf, rng)
            else:
                contact, d, az = IA.pick_horizontal(V, Fsurf, rng, az_range=spec["az_range"], exclude=spec["exclude"])
            cap = 0.3 * float(np.ptp(V @ d))
            # time budget: every poke must fit in t_max even if it runs to the depth cap -> raise v (<= 5 cm/s), else drop to 2 pokes
            vmin = lambda n: n * 2 * (cap + IA.STANDOFF + IA.PR) / (SIM["t_max"] - IA.HOLD0 - n * IA.DWELL - 0.1)
            targets = list(spec["targets"])
            if vmin(len(targets)) > 0.05 and len(targets) > 2:
                targets = targets[:2]
            v_eff = float(min(0.05, max(spec["v"], vmin(len(targets)))))
            spec.update(v_sampled=spec["v"], v=v_eff, targets=targets)
            med = PL.median_material(mats)
            pil, poke_log, gp = poke_pilot(V, T, med, contact, d, v_eff, targets, cap)
            PT, VT = pil["PT"], pil["VT"]; nfr = pil["n_frames"]
            S = SIM["poke"]["S"]; rod7 = PT[::S, 0, 0]; rod_vel = VT[::S, 0, 0]
            Q, B_arm, why = arm_trajectory(rod7, d, contact, rng, V, vertical)
            if Q is not None:
                if cache:
                    os.makedirs(cache_dir, exist_ok=True)
                    np.savez_compressed(cache, PT=PT, VT=VT, nfr=nfr, contact=contact, d=d, cap=cap, Q=Q, B=B_arm, poke_log=json.dumps(poke_log), med=json.dumps(med))
                break
            log(f"  {sid}/{iid}: arm IK failed ({why}), new contact point")
        else:
            return dict(status="arm_ik_failed", failed=[(m["slot"], "arm_ik_failed") for m in mats], segments=[], wall=time.time() - t0)
        q_arm = Q
        g = make_group(V, T, mats, rod_tools())
        PTw = np.repeat(PT, W, axis=1); VTw = np.repeat(VT, W, axis=1)
        out = g.run_graph(fps, nfr, S, PTw, VTw)
        Xall, Fall, Tall = out["X"], out["F"], out["T"]
        cfg_base.update(substeps_per_frame=S, iterations=SIM["poke"]["I"], fps=fps, contact_point=contact.tolist(), poke_direction=d.tolist(),
                        depth_cap=cap, pilot_material=med, pilot_wall_s=pil["wall"])
        rest_sim = V
    nf = Xall.shape[0]; times = np.arange(nf) / fps
    Xw = [Xall[:, g.vstart[w]:g.vstart[w] + len(V)] for w in range(W)]
    res = dict(status="ok", failed=[], wall=time.time() - t0, segments=[])
    for w, m in enumerate(mats):
        ok, why = check_world(Xw[w], rest_sim, T, rod7 if spec["kind"] != "drop" else None, IA.PR, Fsurf=Fsurf)
        if not ok:
            res["failed"].append((m["slot"], why)); continue
        msplit = m.get("split", split)
        segdir = os.path.join(out_root, msplit, sid, iid, f"m{m['slot']:02d}")
        cfg = dict(cfg_base, material=m, segment=f"{msplit}/{sid}/{iid}/m{m['slot']:02d}", contact_ke=contact_ke_for(m["E"], h_edge),
                   contact_ke_rule=f"clip({SIM['contact_ke_scale']} * E * h_edge, {SIM['contact_ke_min']}, {SIM['contact_ke_max']}), h_edge={h_edge:.4f} m")
        write_segment(segdir, (rest_sim, T, Fsurf), Xw[w], times, m, m["slot"], rod7, rod_vel, Q if spec["kind"] != "drop" else Q, B_arm,
                      Fall[:, w], Tall[:, w], poke_log, dict(meta, split=msplit), cfg)
        res["segments"].append(segdir)
    res["wall"] = time.time() - t0
    return res
