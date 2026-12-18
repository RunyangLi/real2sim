"""Render simulated segments (stage 3/5). Each segment folder gets cameras.json and view_00..07/
{rgb.mp4 (H.264), depth.mkv (FFV1 gray16le, unit 0.1 mm, 0 = no hit), mask_obj.mkv, mask_occ.mkv (FFV1 gray, 0/255)}.
usage: python render_group.py [--split ...] [--shape ...] [--batch 4] [--shard i/n] [--threads 4] [--limit N]
Resumable: a segment is done when view_07/.done exists."""
import os, sys, json, time, argparse, glob, threading, queue, numpy as np, h5py, warp as wp
from common import ROOT, log_pid, progress, gpu_free_mib, look_at
import render as R, ur_kin as U

ap = argparse.ArgumentParser()
ap.add_argument("--split", default=""); ap.add_argument("--shape", default=""); ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--shard", default="0/1"); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--data", default=f"{ROOT}/dataset"); ap.add_argument("--crf", type=int, default=20); ap.add_argument("--no_shadows", action="store_true")
ap.add_argument("--segs", default="", help="file with explicit segment dirs")
a, _unknown = ap.parse_known_args()
dev = os.environ.get("NSD_DEV", "cuda:0")
log_pid("render_group " + " ".join(sys.argv[1:]))


def seg_seed(d):
    import hashlib
    return int(hashlib.sha256(os.path.relpath(d, a.data).encode()).hexdigest()[:8], 16)


def list_segments():
    if a.segs:
        return [l.strip() for l in open(a.segs) if l.strip()]
    pat = f"{a.data}/{a.split or '*'}/{a.shape or '*'}/*/m*/sim.h5"
    segs = sorted(os.path.dirname(p) for p in glob.glob(pat))
    return segs


def scene_params(d, h):
    """cameras, light, texture for one segment (deterministic from its path)"""
    rng = np.random.default_rng(seg_seed(d))
    X = h["frames/positions"]; V0 = h["rest/vertices"][:]
    kind = json.loads(h.attrs["interaction"])["kind"]
    track = None
    if kind == "drop":   # cameras follow the object: rig centred on the resting place, translated by the centroid offset each frame
        Xl = X[-1]; C = np.array([X[f].mean(0) for f in range(X.shape[0])]); half = 0.5 * float(np.ptp(Xl[:, 2]))
        center = np.array([C[-1, 0], C[-1, 1], half]); rad = 0.5 * float(np.linalg.norm(np.ptp(V0, 0)))
        Cz = C.copy(); Cz[:, 2] = np.maximum(Cz[:, 2], half)
        track = Cz - center                          # (nfr, 3) translation of the whole rig at every frame
    else:
        center = 0.5 * (V0.max(0) + V0.min(0)); rad = 0.5 * float(np.linalg.norm(np.ptp(V0, 0)))
    rad = max(rad, 0.05) * 1.15
    B = h["tool/ur_base"][:]; avoid = None if kind == "drop" else float(np.arctan2(B[1, 3] - center[1], B[0, 3] - center[0]))
    cams = R.camera_rig(center, rad, rng, avoid_az=avoid)
    el = np.deg2rad(rng.uniform(30, 80)); az = rng.uniform(0, 2 * np.pi)
    light_dir = -np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])     # direction the light travels
    temp = rng.uniform(-1, 1); light_rgb = tuple(np.clip(np.array([1.0 + 0.12 * temp, 1.0, 1.0 - 0.12 * temp]) * rng.uniform(0.75, 1.15), 0, 2).tolist())
    ambient = tuple((np.full(3, rng.uniform(0.15, 0.4)) * np.array([1.0 + 0.05 * temp, 1.0, 1.0 - 0.05 * temp])).tolist())
    tex_seed = int(rng.integers(1 << 30)); tex = R.random_texture(np.random.default_rng(tex_seed))
    return dict(center=center, radius=rad, cams=cams, track=track, light_dir=light_dir, light_rgb=light_rgb, ambient=ambient, tex_seed=tex_seed, tex=tex)


def frame_cams(sp, f):
    """camera transforms of a segment at frame f (static rig, or the tracking rig of a drop)"""
    if sp["track"] is None:
        return [c[0] for c in sp["cams"]]
    o = sp["track"][min(f, len(sp["track"]) - 1)]
    return [look_at(c[1] + o, sp["center"] + o)[0] for c in sp["cams"]]


def write_cameras_json(d, sp, fps, nfr):
    cams = []
    for i, (tf, eye, Rm) in enumerate(sp["cams"]):
        T = np.eye(4); T[:3, :3] = Rm; T[:3, 3] = eye
        cams.append(dict(name=f"view_{i:02d}", role=("ring" if i < 6 else "top" if i == 6 else "low"), cam_to_world=T.tolist(),
                         world_to_cam=np.linalg.inv(T).tolist(), position=eye.tolist(), look_at=sp["center"].tolist()))
    info = dict(convention="camera looks along -Z, +Y up, +X right (OpenGL); pixel (u,v) origin top-left; world z up, table plane z=0",
                intrinsics=R.intrinsics(), fps=fps, n_frames=nfr, depth=dict(file="depth.mkv", codec="ffv1 gray16le", unit_m=R.DEPTH_UNIT,
                zero="no hit", kind="distance along the camera axis (z-depth)", max_m=65535 * R.DEPTH_UNIT),
                masks=dict(mask_obj="visible pixels of the soft object (255)", mask_occ="pixels of the rod and UR arm (255)"),
                rgb=dict(file="rgb.mp4", codec="libx264 yuv420p crf %d" % a.crf), lighting=dict(direction=sp["light_dir"].tolist(), color=list(sp["light_rgb"]),
                ambient=list(sp["ambient"]), shadows=not a.no_shadows), texture_seed=sp["tex_seed"], table_rgb=list(R.TABLE_RGB), cameras=cams)
    if sp["track"] is not None:   # drops: the whole rig (orientation fixed) is translated by this offset at every frame
        info["rig_translation_per_frame"] = np.asarray(sp["track"][:nfr]).round(6).tolist()
        info["rig_note"] = "camera position at frame f = position + rig_translation_per_frame[f]; orientation constant (cameras track the object centroid)"
    json.dump(info, open(f"{d}/cameras.json", "w"), indent=1)


class Encoder(threading.Thread):
    def __init__(self, q):
        super().__init__(daemon=True); self.q = q; self.err = None

    def run(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            try:
                w, args = item
                w.write(*args) if args is not None else w.close()
            except Exception as e:
                self.err = e
            self.q.task_done()


def render_batch(segs):
    t0 = time.time(); hs = [h5py.File(f"{d}/sim.h5", "r") for d in segs]
    V0 = hs[0]["rest/vertices"][:]; T = hs[0]["rest/tets"][:]; Fs = hs[0]["rest/surface_tris"][:]
    sps = [scene_params(d, h) for d, h in zip(segs, hs)]
    sc = R.RenderScene(V0, T, Fs, [sp["tex"] for sp in sps], device=dev, shadows=not a.no_shadows)
    nfr = [h["frames/positions"].shape[0] for h in hs]; fps = [int(h.attrs["fps"]) for h in hs]
    writers = []; qs = []; encs = []
    for i, d in enumerate(segs):
        write_cameras_json(d, sps[i], fps[i], nfr[i])
        ws = [R.ViewWriter(f"{d}/view_{v:02d}", fps[i], crf=a.crf) for v in range(8)]; writers.append(ws)
    nq = max(1, a.threads); qs = [queue.Queue(maxsize=64) for _ in range(nq)]; encs = [Encoder(q) for q in qs]
    for e in encs:
        e.start()
    pos = [h["frames/positions"] for h in hs]; rod = [h["tool/rod_pose"][:] for h in hs]; Q = [h["tool/ur_joints"][:] for h in hs]
    B = [h["tool/ur_base"][:] for h in hs]
    last = [None] * len(segs); nimg = 0; fk = R.ArmFK()
    for f in range(max(nfr)):
        fi = [min(f, n - 1) for n in nfr]
        Xw = [pos[i][fi[i]] for i in range(len(segs))]
        rod7 = np.stack([rod[i][fi[i]] for i in range(len(segs))])
        links = np.stack([fk.poses(Q[i][fi[i]], B[i]) for i in range(len(segs))])
        sc.set_frame(Xw, rod7, links)
        for i in range(len(segs)):
            if f >= nfr[i]:
                continue
            rgb, d16, mo, mc = sc.render_world(i, frame_cams(sps[i], f), sps[i]["light_dir"], sps[i]["light_rgb"], sps[i]["ambient"])
            for v in range(8):
                qs[(i * 8 + v) % nq].put((writers[i][v], (rgb[v], d16[v], mo[v], mc[v])))
            nimg += 8
    for i in range(len(segs)):
        for v in range(8):
            qs[(i * 8 + v) % nq].put((writers[i][v], None))
    for q in qs:
        q.put(None)
    for e in encs:
        e.join()
        if e.err:
            raise e.err
    for d in segs:
        open(f"{d}/view_07/.done", "w").write(time.strftime('%F %T'))
    for h in hs:
        h.close()
    return nimg, time.time() - t0


if __name__ == "__main__":
    segs = [d for d in list_segments() if not os.path.exists(f"{d}/view_07/.done")]
    k, n = map(int, a.shard.split("/")); segs = segs[k::n]
    if a.limit:
        segs = segs[:a.limit]
    # batches of segments that share a mesh (same group)
    groups = {}
    for d in segs:
        groups.setdefault(os.path.dirname(d), []).append(d)
    batches = [v[i:i + a.batch] for v in groups.values() for i in range(0, len(v), a.batch)]
    print(len(segs), "segments,", len(batches), "batches", flush=True); tot_img = 0; tot_t = 0.0
    for bi, b in enumerate(batches):
        if os.path.exists(f"{ROOT}/run/STOP"):
            print("STOP file present", flush=True); sys.exit(3)
        nimg, dt = render_batch(b); tot_img += nimg; tot_t += dt
        progress("render " + os.path.relpath(b[0], a.data) + f" +{len(b) - 1}", dt, True, json.dumps(dict(images=nimg, img_per_s=round(nimg / dt, 1))))
        print(time.strftime('%T'), os.path.relpath(b[0], a.data), len(b), nimg, f"{dt:.1f}s", f"{nimg / dt:.0f} img/s", flush=True)
    print("RENDER_DONE", tot_img, round(tot_t, 1), flush=True)
