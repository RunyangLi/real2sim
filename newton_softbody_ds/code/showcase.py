"""Showcase video of one simulated segment (not part of the dataset): left = wide overview camera that shows the whole UR5e,
right = 4 of the 8 dataset views (decoded from the segment's files when rendered, else rendered now) with the object-mask outline.
usage: python showcase.py SEGDIR OUT.mp4 [--fps_out 30] [--crf 24]"""
import os, sys, json, argparse, numpy as np, h5py, av
import render as R, render_group as RG
from PIL import Image, ImageDraw, ImageFont
from common import look_at

ap = argparse.ArgumentParser(); ap.add_argument("seg"); ap.add_argument("out"); ap.add_argument("--crf", type=int, default=24); ap.add_argument("--max_frames", type=int, default=0)
a, _ = ap.parse_known_args(); dev = os.environ.get("NSD_DEV", "cuda:0")
d = a.seg; h = h5py.File(f"{d}/sim.h5", "r")
sp = RG.scene_params(d, h)
sc = R.RenderScene(h["rest/vertices"][:], h["rest/tets"][:], h["rest/surface_tris"][:], [sp["tex"]], device=dev)
fk = R.ArmFK(); B = h["tool/ur_base"][:]; X = h["frames/positions"]; rod = h["tool/rod_pose"][:]; Q = h["tool/ur_joints"][:]
mat = dict(h["material"].attrs); inter = json.loads(h.attrs["interaction"]); Frod = h["forces/rod_force"][:]; Ftab = h["forces/table_force"][:]; ftime = h["forces/time"][:]
try:
    import yaml; cfg = yaml.safe_load(open(f"{d}/config.yaml")); d_ax = np.asarray(cfg.get("poke_direction", [0, 0, -1.0]))
except Exception:
    d_ax = np.array([0, 0, -1.0])
try:
    font = ImageFont.truetype("DejaVuSans.ttf", 15)
except Exception:
    font = ImageFont.load_default()
nfr = X.shape[0] if not a.max_frames else min(a.max_frames, X.shape[0]); fps = int(h.attrs["fps"])
# overview camera: looks at the midpoint between object and arm base from 1.6x their distance, 35 deg elevation
c_obj = sp["center"]; c_arm = B[:3, 3] + np.array([0, 0, 0.35]); mid = 0.5 * (c_obj + c_arm)
span = max(0.6, np.linalg.norm(c_obj - c_arm) + 0.5)
side = np.cross([0, 0, 1.0], c_arm - c_obj); side = side / (np.linalg.norm(side) + 1e-9)
eye = mid + span * 1.1 * (0.8 * side + 0.0 * (c_obj - c_arm)) + np.array([0, 0, span * 0.75])
_it = json.loads(h.attrs["interaction"])
if _it["kind"] == "drop":       # frame the whole fall: from the release height down to the landing spot
    Cc = np.array([X[f].mean(0) for f in range(X.shape[0])]); rr = sp["radius"]       # bounding sphere of the whole centroid path
    lo = Cc.min(0) - rr; hi = Cc.max(0) + rr; lo[2] = 0.0; mid = 0.5 * (lo + hi); ext = 0.5 * float(np.linalg.norm(hi - lo))
    away = c_obj[:2] - B[:2, 3]; away = away / (np.linalg.norm(away) + 1e-9)          # look from the side opposite the parked arm
    side = np.array([-away[1], away[0], 0.0]); dv = np.array([0.85 * away[0] + 0.4 * side[0], 0.85 * away[1] + 0.4 * side[1], 0.4])
    eye = mid + 1.08 * ext / np.sin(np.deg2rad(0.5 * R.FOV_DEG)) * dv / np.linalg.norm(dv)
ov_tf, _ = look_at(eye, mid, up=(0, 0, 1.0)); print("overview eye", eye.round(3), "mid", mid.round(3), "dist", round(float(np.linalg.norm(eye - mid)), 3))
views = [0, 2, 4, 6]
dec = {}
if os.path.exists(f"{d}/view_07/.done"):
    for v in views:
        with av.open(f"{d}/view_{v:02d}/rgb.mp4") as c:
            dec[v] = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        with av.open(f"{d}/view_{v:02d}/mask_obj.mkv") as c:
            dec[(v, "m")] = [f.to_ndarray(format="gray") > 127 for f in c.decode(video=0)]
cams = None
out = av.open(a.out, "w"); st = out.add_stream("libx264", rate=fps); st.width = 1024; st.height = 512; st.pix_fmt = "yuv420p"; st.options = {"crf": str(a.crf), "preset": "medium"}


def edge(m):
    e = np.zeros_like(m); e[1:-1, 1:-1] = m[1:-1, 1:-1] & ~(m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]); return e


for f in range(nfr):
    sc.set_frame([X[f]], rod[f][None], fk.poses(Q[f], B)[None])
    cams = RG.frame_cams(sp, f)
    rgb, dep, mo, _ = sc.render_world(0, [ov_tf] + cams[1:], sp["light_dir"], sp["light_rgb"], sp["ambient"])
    left = rgb[0].copy(); left[np.asarray(dep[0]) == 0] = (150, 156, 168)      # overview only: grey sky instead of black
    if not dec:
        rgb2, _, mo2, _ = sc.render_world(0, cams, sp["light_dir"], sp["light_rgb"], sp["ambient"])
    tiles = []
    for v in views:
        img = (dec[v][f] if dec else rgb2[v]).copy(); m = dec[(v, "m")][f] if dec else mo2[v] > 127
        e = edge(m); e[1:] |= e[:-1]; e[:, 1:] |= e[:, :-1]; img[e] = (255, 230, 0); tiles.append(img[::2, ::2])
    right = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
    frame = np.concatenate([left, right], 1)
    t = f / fps; k = min(np.searchsorted(ftime, t), len(ftime) - 1); Fa = float(-Frod[k] @ d_ax) if len(ftime) else 0.0
    im = Image.fromarray(frame); dr = ImageDraw.Draw(im)
    txt = [f"E = {mat['E'] / 1e3:.1f} kPa   nu = {mat['nu']:.2f}   rho = {mat['rho']:.0f} kg/m3",
           f"k_damp = {mat['k_damp']:.2f} Pa s   mu_table = {mat['mu_table']:.2f}   mu_rod = {mat['mu_tool']:.2f}",
           (f"t = {t:4.2f} s    rod force (axial) = {Fa:5.2f} N    targets {inter.get('targets', [])} N, v = {100 * inter.get('v', 0):.1f} cm/s"
            if inter["kind"] != "drop" else f"t = {t:4.2f} s    drop height {inter['height']} m    table force = {np.linalg.norm(Ftab[k]):6.2f} N")]
    for i, l in enumerate(txt):
        dr.text((8, 6 + 19 * i), l, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    frame = np.ascontiguousarray(np.asarray(im))
    for p in st.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
        out.mux(p)
for p in st.encode():
    out.mux(p)
out.close(); print("SHOWCASE", a.out, nfr, "frames", os.path.getsize(a.out), "bytes")
