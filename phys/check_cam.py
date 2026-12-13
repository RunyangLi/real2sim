"""Which way do the Kinect extrinsics go, and do the dataset meshes line up with the colour frames?
python check_cam.py TAKE_DIR FRAME OUT.jpg   -> prints projection statistics, writes a mosaic of crops with the mesh vertices drawn in red."""
import sys, json, glob, numpy as np, cv2

take, f, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
objs = sorted(glob.glob(take + "/meshes/*.obj"))
V = np.array([l.split()[1:4] for l in open(objs[f - 1]) if l.startswith("v ")], float) * 1e-3
print("mesh file", objs[f - 1].split("/")[-1], "vertices", len(V), "centre [m]", V.mean(0).round(3))
tiles = []
for cam in (0, 1):
    C = json.load(open(f"{take}/kinect/{cam}/camera_parameters.json"))
    K = np.array(C["color_intrinsics"]); D = np.array(C["color_dist_coeffs"]); E = np.array(C["color_extrinsics"])
    img = cv2.imread(f"{take}/kinect/{cam}/color/{f:05d}.png"); h, w = img.shape[:2]
    print("camera", cam, "image", w, "x", h)
    small = cv2.resize(img, (640, 360)); best = None
    for name, M in (("as given", E), ("inverted", np.linalg.inv(E))):
        Pc = V @ M[:3, :3].T + M[:3, 3]; front = Pc[:, 2] > 0
        if front.sum() == 0:
            print("  %-8s: no vertex in front" % name); continue
        uv = cv2.projectPoints(V[front], cv2.Rodrigues(M[:3, :3])[0], M[:3, 3], K, D)[0].reshape(-1, 2)
        ins = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        print("  %-8s: in front %.2f, inside image %.2f, depth median %.3f m, pixel centre %s, pixel extent %s" % (
            name, front.mean(), ins.mean(), np.median(Pc[:, 2]), np.median(uv, 0).round(0), (uv.max(0) - uv.min(0)).round(0)))
        if ins.mean() > 0.5 and (best is None or ins.mean() > best[0]):
            best = (ins.mean(), name, uv[ins])
    if best is not None:
        im = img.copy()
        for u, v in best[2][::3].astype(int):
            cv2.circle(im, (int(u), int(v)), 2, (0, 0, 255), -1)
        c = np.median(best[2], 0).astype(int); x0, y0 = max(c[0] - 450, 0), max(c[1] - 450, 0)
        a = cv2.resize(img[y0 : y0 + 900, x0 : x0 + 900], (360, 360)); b = cv2.resize(im[y0 : y0 + 900, x0 : x0 + 900], (360, 360))
        cv2.putText(b, "cam %d, extrinsics %s" % (cam, best[1]), (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        tiles.append(np.hstack([a, b]))
    tiles.append(np.hstack([small[:, :360], small[:, 280:]]))
cv2.imwrite(out, np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 75])
print("wrote", out)
