"""Side-by-side videos: dataset on the left, simulation with the identified parameters on the right.
python make_videos.py poke|drop|both [drop index 1-3]"""
import sys, os, json, glob, time, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import render_lib as RL

OUT = "out/video"; os.makedirs(OUT, exist_ok=True)
FONT = next((p for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
                         "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"] if os.path.exists(p)), None)
FP = FontProperties(fname=FONT, size=11) if FONT else None
FPs = FontProperties(fname=FONT, size=9.5) if FONT else None
W = 960; PANEL = 480
MAT = json.load(open("out/agent3/result.json"))["structures"]["agent final"]      # identified material (all drops + pokes 1-2)


def font(sz):
    return ImageFont.truetype(FONT, sz, index=2) if FONT else ImageFont.load_default()


def header(texts, h=48, sub=None):
    im = Image.new("RGB", (W, h), (255, 255, 255)); d = ImageDraw.Draw(im)
    for x, t in texts:
        d.text((x, 6), t, fill=(20, 20, 20), font=font(19))
    if sub:
        for x, t in sub:
            d.text((x, 29), t, fill=(90, 90, 90), font=font(14))
    return np.asarray(im)


def strip(t, series, ylabel, h, spans=None, ylim=None):
    """Static plot under the panels; returns the image and the pixel column of every time sample (for the cursor)."""
    fig = plt.figure(figsize=(W / 100, h / 100), dpi=100); ax = fig.add_axes([0.075, 0.25, 0.905, 0.66])
    for lo, hi, lab, col in spans or []:
        ax.axvspan(lo, hi, color=col, lw=0); ax.text(0.5 * (lo + hi), 0.97, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontproperties=FPs)
    for y, lab, col, ls in series:
        ax.plot(t, y, color=col, ls=ls, lw=1.6, label=lab)
    ax.set_xlim(t[0], t[-1]);  ax.set_xlabel("时间 (s)", fontproperties=FPs); ax.set_ylabel(ylabel, fontproperties=FPs)
    if ylim:
        ax.set_ylim(*ylim)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(prop=FPs, loc="upper right", bbox_to_anchor=(1.0, 0.86), frameon=False)
    fig.canvas.draw(); img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    xs = [ax.transData.transform((tt, 0))[0] for tt in t]; bb = ax.get_window_extent(); y0, y1 = int(h - bb.y1), int(h - bb.y0)
    plt.close(fig)
    return img, xs, (y0, y1)


def compose(head, left, right, st, xs, k):
    s = st.copy(); x = int(round(xs[k])); cv2.line(s, (x, rows[0]), (x, rows[1]), (220, 40, 40), 2)
    row = np.hstack([left, np.full((PANEL, 0, 3), 255, np.uint8), right])
    return np.vstack([head, row, s])


def write_video(path, frames, fps):
    try:
        import imageio.v2 as iio
        w = iio.get_writer(path, fps=fps, codec="libx264", quality=None, macro_block_size=16,
                           ffmpeg_params=["-crf", "25", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
        for f in frames:
            w.append_data(f)
        w.close()
    except Exception as e:
        print("libx264 through imageio failed:", repr(e)[:300]); path = path.replace(".mp4", "_mp4v.mp4")
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frames[0].shape[1], frames[0].shape[0]))
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
    print("wrote", path, os.path.getsize(path), "bytes", flush=True)
    return path


# ------------------------------------------------------------------ poke take FoamDice T1, Kinect camera 0
def poke():
    global rows
    import physid as PI
    t0 = time.time()
    P = PI.Problem("takes/FoamDice_T1.npz", "takes/FoamDice_T1_frames.npz", None, None, out="out/agent3", workers=1)
    sp = dict(PI.DEFAULT_SIM, fl=0.3, al=2.0); take = os.path.expanduser("~/pokeflex_work/data/FoamDice_T1")
    objs = sorted(glob.glob(take + "/meshes/*.obj")); yf = float(np.load("takes/FoamDice_T1.npz")["ext"][0, 1]) * 1e-3
    C = json.load(open(take + "/kinect/0/camera_parameters.json")); K = np.array(C["color_intrinsics"]); D = np.array(C["color_dist_coeffs"]); E = np.array(C["color_extrinsics"])
    V0 = RL.read_obj(objs[0])[0] * 1e-3
    uv = cv2.projectPoints(V0, cv2.Rodrigues(E[:3, :3])[0], E[:3, 3], K, D)[0].reshape(-1, 2)
    c = np.median(uv, 0); ext = (uv.max(0) - uv.min(0)).max(); side = 2.4 * ext; x0, y0 = c[0] - side / 2, c[1] - side / 2 - 0.14 * side
    cam = RL.Camera(K, E[:3, :3], E[:3, 3], D, x0, y0, side, PANEL, 2)
    print("crop window x0 %.0f y0 %.0f side %.0f px" % (x0, y0, side), flush=True)
    runs = P.runs; sims = []
    for p, (i0, i1) in enumerate(runs, 1):
        X = np.load(P.path(sp, p))["X"].astype(float); assert len(X) == i1 - i0 + 1, (len(X), i0, i1)
        Vw, VT, F, FT, tex = RL.read_obj(objs[i0]); col = RL.face_colors(VT, FT, tex)
        T, Wb, off, dist = RL.embed(RL.to_sim(Vw * 1e-3, yf), X[0], P.tri)
        print("poke %d: skin from dataset frame %d, %d vertices; distance to the simulated surface median %.1f mm, 95th pct %.1f mm" % (
            p, i0 + 1, len(Vw), 1e3 * np.median(dist), 1e3 * np.percentile(dist, 95)), flush=True)
        sims.append(dict(X=X, T=T, W=Wb, off=off, F=F, col=col, i0=i0, i1=i1))
    # force: identified material over the whole take (all four pokes in one time line)
    Z = np.load("out/agent2/final.npz"); Fe, Fm = Z["agent_final_Fe"].astype(float), Z["Fm"].astype(float); dt = 1.0 / 30.0; n = len(Fe)
    dF = np.diff(np.vstack([np.zeros((1, 3)), Fe]), axis=0); lag = np.maximum(np.arange(n)[:, None] - np.arange(n)[None, :], 0) * dt
    g = [a for a, _ in MAT["terms"]]; Fp = (1.0 - sum(g)) * Fe
    for gi, ti in MAT["terms"]:
        Fp = Fp + gi * (ti / dt) * (1.0 - np.exp(-dt / ti)) * (np.tril(np.exp(-lag / ti)) @ dF)
    Fp = Fp * MAT["E"] / PI.E0; Fp[Fp[:, 2] < 0] = 0.0
    t = np.arange(n) * dt; names = ["戳 1（拟合）", "戳 2（拟合）", "戳 3（验证）", "戳 4（测试）"]; cols = ["#e8eef6", "#e8eef6", "#fbeed5", "#f6dede"]
    st, xs, rows = strip(t, [(Fm[:, 2], "实测", "#222222", "-"), (Fp[:, 2], "仿真（辨识出的材料）", "#1f77b4", "-")], "杆上的力 (N)", 208,
                         spans=[(t[a], t[b], names[k], cols[k]) for k, (a, b) in enumerate(runs)], ylim=(-3, 100))
    head = header([(16, "原始视频（Kinect 相机 0）"), (PANEL + 16, "仿真（同一相机视角）")],
                  sub=[(16, "FoamDice 戳 T1，30 帧/秒，原速"), (PANEL + 16, "E 瞬时 %.1f kPa，长期 %.1f kPa，松弛谱 3 ms / 0.3 s；骰子放在桌上" % (MAT["E"] / 1e3, MAT["E_inf"] / 1e3))])
    floor = np.array([[c_ + dx, 0.0, c2 + dz] for dx, dz in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))
                      for c_, c2 in [(V0[:, 0].mean(), V0[:, 2].mean())]]); floor[:, 1] = yf; fF = np.array([[0, 1, 2], [0, 2, 3]])
    frames = []
    for f in range(n):
        img = cv2.imread(f"{take}/kinect/0/color/{f + 1:05d}.png"); h, w = img.shape[:2]
        xa, ya, s = int(round(x0)), int(round(y0)), int(round(side)); pad = cv2.copyMakeBorder(img, s, s, s, s, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        left = cv2.cvtColor(cv2.resize(pad[ya + s : ya + 2 * s, xa + s : xa + 2 * s], (PANEL, PANEL), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        k = next((j for j, (a, b) in enumerate(runs) if a <= f <= b), None)
        if k is None:
            k = 0 if f < runs[0][0] else max(j for j, (a, b) in enumerate(runs) if b < f); idx = 0 if f < runs[k][0] else len(sims[k]["X"]) - 1
        else:
            idx = f - runs[k][0]
        S = sims[k]; skin = RL.to_world(RL.carry(S["X"][idx], P.tri, S["T"], S["W"], S["off"]), yf)
        u = P.tk["axis"][f] if P.tk["axis"][f][2] > 0 else -P.tk["axis"][f]
        rv, rf = RL.cylinder(P.tk["tip"][f], u, 0.010, 0.19); rv = RL.to_world(rv, yf)
        canvas = RL.new_canvas(cam, (245, 245, 245)); RL.draw(canvas, cam, floor, fF, np.array([[196, 214, 196]] * 2, float), ambient=1.0)
        nod = RL.draw(canvas.copy(), cam, skin, S["F"], S["col"])                                   # dice alone
        Vall = np.vstack([skin, rv]); Fall = np.vstack([S["F"], rf + len(skin)]); Call = np.vstack([S["col"], np.tile([150.0, 150.0, 160.0], (len(rf), 1))])
        withrod = RL.draw(canvas, cam, Vall, Fall, Call)
        right = RL.finish(cv2.addWeighted(withrod, 0.55, nod, 0.45, 0.0), cam)                     # stick drawn half transparent
        frames.append(compose(head, left, right, st, xs, f))
        if f in (19, 85):
            cv2.imwrite(f"{OUT}/preview_poke_f{f + 1}.jpg", cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
    print("poke frames %d in %.0f s" % (len(frames), time.time() - t0), flush=True)
    return write_video(f"{OUT}/poke_T1_side_by_side.mp4", frames, 30)


# ------------------------------------------------------------------ dropping take (no camera images in the archive)
def drop(i=2, slow=4):
    global rows
    import drop_eval as DE
    t0 = time.time()
    prob = DE.DropProblem("takes/FoamDice_drops.npz", "takes/dice_mesh_d22.npz", "takes/drop_poses.npz", "takes/drop_flight.npz")
    th = dict(E=float(MAT["E"]), nu=0.1, terms=tuple((float(a), float(b)) for a, b in MAT["terms"]), mu_f=0.3)
    j0 = prob.start[i]["j0"]; nf = prob.n_frames(i, full=True); r = prob.simulate(i, th, n_frames=nf); X = r["x"].astype(float); com = r["com"]
    yf = 0.278134; objs = sorted(glob.glob(os.path.expanduser(f"~/pokeflex_work/data/FoamDice_drop_T{i + 1}") + "/*/meshes/*.obj"))
    data = []
    for k in range(nf):
        Vw, VT, F, FT, tex = RL.read_obj(objs[j0 + k]); data.append((Vw * 1e-3, F, RL.face_colors(VT, FT, tex)))
    Vs, Fs, Cs = data[0]; T, Wb, off, dist = RL.embed(RL.to_sim(Vs, yf), X[0], prob.tri)
    print("drop %d: frames %d-%d, skin %d vertices, distance to the simulated surface median %.1f mm, 95th pct %.1f mm; sim + loading %.0f s" % (
        i + 1, j0 + 1, j0 + nf, len(Vs), 1e3 * np.median(dist), 1e3 * np.percentile(dist, 95), time.time() - t0), flush=True)
    skins = [RL.to_world(RL.carry(X[k], prob.tri, T, Wb, off), yf) for k in range(nf)]
    # camera following the dataset dice: horizontal view across the travel, 20 deg from above, 0.65 m wide view, same for both panels
    cen = np.array([d[0].mean(0) for d in data]); tr = cen[-1] - cen[0]; p = np.array([-tr[2], 0.0, tr[0]]); p /= np.linalg.norm(p)
    sm = np.array([np.convolve(np.pad(cen[:, j], 3, mode="edge"), np.ones(7) / 7, mode="valid") for j in range(3)]).T   # smoothed target
    D = 2.0; el = np.deg2rad(20.0); dirn = np.cos(el) * p + np.sin(el) * np.array([0.0, 1.0, 0.0]); fpx = PANEL * D / 0.65
    cams = []
    for k in range(nf):
        K, R, tv = RL.Camera.look_at(sm[k] + D * dirn, sm[k], fpx, PANEL / 2, PANEL / 2); cams.append(RL.Camera(K, R, tv, None, 0.0, 0.0, PANEL, PANEL, 2))
    allp = np.vstack([d[0][::40] for d in data] + [s[::40] for s in skins])
    fV, fF, fc = RL.checker(allp[:, 0].min() - 0.6, allp[:, 0].max() + 0.6, allp[:, 2].min() - 0.6, allp[:, 2].max() + 0.6, yf)
    t = np.arange(nf) / 60.0; zo = 1e3 * prob.poses[i]["t"][j0 : j0 + nf, 2]; zs = 1e3 * com[:, 2]
    st, xs, rows = strip(t, [(zo, "数据（每帧网格拟合的骰子中心）", "#222222", "-"), (zs, "仿真", "#1f77b4", "-")], "中心高度 (mm)", 192, ylim=(0, 1000))
    head = header([(16, "数据集重建网格（掉落没有原始视频）"), (PANEL + 16, "仿真（同一个跟拍视角）")],
                  sub=[(16, "FoamDice 掉落 T%d，60 帧/秒，%d 倍慢放" % (i + 1, slow)), (PANEL + 16, "材料用戳 1-2 和另外两次掉落拟合，这次掉落没参与拟合")])
    frames = []
    for k in range(nf):
        cam = cams[k]
        a = RL.new_canvas(cam); RL.draw(a, cam, fV, fF, fc, ambient=1.0); left = RL.finish(RL.draw(a, cam, data[k][0], data[k][1], data[k][2]), cam)
        b = RL.new_canvas(cam); RL.draw(b, cam, fV, fF, fc, ambient=1.0); right = RL.finish(RL.draw(b, cam, skins[k], Fs, Cs), cam)
        frames.append(compose(head, left, right, st, xs, k))
        if k in (2, 4, 20):
            cv2.imwrite(f"{OUT}/preview_drop{i + 1}_k{k}.jpg", cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
    print("drop frames %d in %.0f s" % (len(frames), time.time() - t0), flush=True)
    return write_video(f"{OUT}/drop{i + 1}_side_by_side.mp4", frames, 60 // slow)


rows = (0, 0)
if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "both"; di = int(sys.argv[2]) - 1 if len(sys.argv) > 2 else 2
    if what in ("drop", "both"):
        drop(di)
    if what in ("poke", "both"):
        poke()
