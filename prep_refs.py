"""PokeFlex take -> reference inputs for `real2sim-harness generate`.
Rest-state still from each of the 6 fixed cameras (frame 1, before contact) + two poking videos."""
import sys, glob, os, cv2
obj = sys.argv[1]
src = os.path.expanduser(f"~/pokeflex_work/data/{obj}_T1")
out = os.path.expanduser(f"~/r2s_pokeflex/refs/{obj}"); os.makedirs(out, exist_ok=True)
def fit(im, m=1600):
    s = m / max(im.shape[:2]); return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im
for rig in ("volucam", "realsense", "kinect"):
    for i in ("0", "1"):
        fr = sorted(glob.glob(f"{src}/{rig}/{i}/color/*"))
        cv2.imwrite(f"{out}/rest_{rig}{i}.jpg", fit(cv2.imread(fr[0])), [cv2.IMWRITE_JPEG_QUALITY, 92])
        if (rig, i) in (("volucam", "0"), ("realsense", "0")):
            a = fit(cv2.imread(fr[0]), 960); h, w = a.shape[:2]; h -= h % 2; w -= w % 2
            vw = cv2.VideoWriter(f"{out}/poke_{rig}{i}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
            for f in fr: vw.write(fit(cv2.imread(f), 960)[:h, :w])
            vw.release()
        print(rig, i, len(fr), "frames", os.path.basename(fr[0]))
