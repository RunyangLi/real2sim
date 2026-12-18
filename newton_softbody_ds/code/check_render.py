"""Decode rendered segments and check them; optionally write preview videos.
usage: python check_render.py --segs file_or_glob [--preview N] [--out report.json]
Checks per segment: every stream has n_frames frames of 512x512; object and occluder masks never overlap; every object-mask pixel
has depth > 0; object visible in >= 1 view in every frame; area continuity of the object mask per view (relative jump between
consecutive frames > 0.5 of max(area, 400 px), with no matching change of the occluder mask and the object not touching the
image border or the rod/arm mask in either frame, is flagged; drops may start outside every view)."""
import os, sys, json, glob, argparse, numpy as np, av, h5py
from common import ROOT

ap = argparse.ArgumentParser(); ap.add_argument("--segs", required=True); ap.add_argument("--preview", type=int, default=0)
ap.add_argument("--out", default=f"{ROOT}/logs/check_render.json"); ap.add_argument("--prevdir", default=f"{ROOT}/preview")
a = ap.parse_args()


def decode(fn, fmt):
    with av.open(fn) as c:
        return np.stack([fr.to_ndarray(format=fmt) for fr in c.decode(video=0)])


def edge(m):
    e = np.zeros_like(m)
    e[1:-1, 1:-1] = m[1:-1, 1:-1] & ~(m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:])
    return e


def check(d, preview_path=None):
    nfr = h5py.File(f"{d}/sim.h5", "r")["frames/positions"].shape[0]; rep = dict(seg=d, n_frames=nfr, problems=[])
    vis = np.zeros((8, nfr), bool); tiles = []
    for v in range(8):
        vd = f"{d}/view_{v:02d}"
        rgb = decode(f"{vd}/rgb.mp4", "rgb24"); dep = decode(f"{vd}/depth.mkv", "gray16le")
        mo = decode(f"{vd}/mask_obj.mkv", "gray") > 127; mc = decode(f"{vd}/mask_occ.mkv", "gray") > 127
        for nm, arr in (("rgb", rgb), ("depth", dep), ("mask_obj", mo), ("mask_occ", mc)):
            if arr.shape[0] != nfr or arr.shape[1:3] != (512, 512):
                rep["problems"].append(f"view{v} {nm} shape {arr.shape} != ({nfr},512,512)")
        n = min(len(mo), len(mc), len(dep))
        ov = int((mo[:n] & mc[:n]).sum())
        if ov:
            rep["problems"].append(f"view{v} mask overlap {ov} px")
        nd = int((mo[:n] & (dep[:n] == 0)).sum())
        if nd:
            rep["problems"].append(f"view{v} {nd} object pixels without depth")
        A = mo.reshape(len(mo), -1).sum(1).astype(float); Ao = mc.reshape(len(mc), -1).sum(1).astype(float); vis[v, :len(A)] = A > 0
        dil = mo.copy()
        for _ in range(2):
            dil[:, 1:] |= dil[:, :-1]; dil[:, :-1] |= dil[:, 1:]; dil[:, :, 1:] |= dil[:, :, :-1]; dil[:, :, :-1] |= dil[:, :, 1:]
        touch = (dil & mc).reshape(len(mo), -1).any(1)                 # object adjacent to the rod/arm (occlusion boundary)
        border = mo[:, 0, :].any(1) | mo[:, -1, :].any(1) | mo[:, :, 0].any(1) | mo[:, :, -1].any(1)   # object cut by the image border
        dA = np.abs(np.diff(A)); dAo = np.abs(np.diff(Ao))
        jump = (dA > 0.5 * np.maximum(A[:-1], 400)) & (dAo < 0.5 * dA) & ~border[:-1] & ~border[1:] & ~touch[:-1] & ~touch[1:]
        if jump.any():
            rep["problems"].append(f"view{v} area jumps at frames {np.where(jump)[0][:5].tolist()}")
        rep[f"view{v}_area_px"] = [float(A.min()), float(np.median(A)), float(A.max())]
        if preview_path:
            img = rgb[:n].copy(); e = np.stack([edge(m) for m in mo[:n]])
            img[e] = (255, 255, 0); tiles.append(img[:, ::2, ::2])
    inv = int((~vis.any(0)).sum()); rep["frames_invisible_all_views"] = inv
    kind = json.loads(h5py.File(f"{d}/sim.h5", "r").attrs["interaction"])["kind"]
    if inv and kind != "drop":      # a dropped object may start above every camera's field of view
        rep["problems"].append(f"object invisible in all views at {inv} frames")
    if preview_path and tiles:
        n = min(len(t) for t in tiles); top = np.concatenate([t[:n] for t in tiles[:4]], 2); bot = np.concatenate([t[:n] for t in tiles[4:]], 2)
        frames = np.concatenate([top, bot], 1)
        fps = json.load(open(f"{d}/cameras.json"))["fps"]
        with av.open(preview_path, "w") as c:
            st = c.add_stream("libx264", rate=fps); st.width = frames.shape[2]; st.height = frames.shape[1]; st.pix_fmt = "yuv420p"; st.options = {"crf": "23"}
            for fr in frames:
                for p in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")):
                    c.mux(p)
            for p in st.encode():
                c.mux(p)
    rep["ok"] = not rep["problems"]
    return rep


if __name__ == "__main__":
    segs = [l.strip() for l in open(a.segs)] if os.path.isfile(a.segs) else sorted(os.path.dirname(os.path.dirname(p)) for p in glob.glob(a.segs + "/view_07/.done"))
    os.makedirs(a.prevdir, exist_ok=True); reps = []
    pv = set(np.linspace(0, len(segs) - 1, a.preview).round().astype(int).tolist()) if a.preview else set()
    for i, d in enumerate(segs):
        name = os.path.relpath(d, f"{ROOT}/dataset").replace("/", "_") if d.startswith(ROOT) else os.path.basename(d)
        r = check(d, f"{a.prevdir}/{name}.mp4" if i in pv else None); reps.append(r)
        print(("OK  " if r["ok"] else "BAD ") + d, "; ".join(r["problems"][:3]), flush=True)
    json.dump(reps, open(a.out, "w"), indent=0)
    print("CHECK_DONE", len(reps), "ok", sum(r["ok"] for r in reps))
