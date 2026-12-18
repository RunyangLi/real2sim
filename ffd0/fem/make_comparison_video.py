#!/usr/bin/env python3
"""对比视频：原视频 / 辨识前 / 辨识后，每个物体一段。

三列：
  原视频    数据集的 RGB 帧（MPM 仿的）
  辨识前    SAM 3D 几何 + 优化的起点参数（E = 1e5 Pa、ν = 0.25、初速度 0），用这里的 FEM 仿真
  辨识后    “尺度 + FFD + 物理一起调”那次运行的结果（params.json），用同一个 FEM 仿真
两行：训练用的相机（相机 0）和一个留出的相机（相机 6）。仿真那两列上的黑线是原视频里物体的轮廓（数据集掩码）。
数据是 20 fps、24 帧；视频按 6 帧/秒慢放，每个物体放两遍。

用法：
  python make_comparison_video.py --inputs ~/vx/out/fem_inputs --runs ~/vx/out/fem_pipeline \
      --init_root ~/vx/out/ffd_sam3d --mono_root "~/vx/data/MonoPhysics Dataset" \
      --metrics ../results/fem/fem_pipeline_metrics.csv --out fem_comparison.mp4
需要：jax、opencv-python、pillow、pandas、ffmpeg，以及一个中文字体（默认找 Noto Sans CJK）。
"""
import argparse, glob, json, os, subprocess, sys

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

W, H, PANEL, NATIVE, SS = 1920, 1080, 480, 512, 2
COL_X, ROW_Y = (400, 902, 1404), (92, 588)
BG, INK, MUTED = (243, 243, 240), (28, 28, 28), (110, 110, 110)
C_BEFORE, C_AFTER, C_BAD = (74, 118, 180), (214, 122, 36), (176, 48, 40)      # 文字用的颜色
S_BEFORE, S_AFTER = (112, 152, 208), (238, 150, 62)                                  # 实体的底色（比文字浅一点）
OBJS = ["CHICKEN_NESTING", "PEEKABOO_ROLLER", "TWISTED_PUZZLE", "WHALE_WHISTLE_6PCS_SET", "BIRD_RATTLE"]
FPS_IN, N_TRAIN = 6, 16


# ----------------------------------------------------------------------------- 仿真
def simulate(obj, inputs, runs, init_root, video="dataset", nv=12, sub=3, ref_cam=0):
    """辨识前、辨识后各仿一遍（全部帧），并算出表里要显示的数。返回 dict。"""
    import fem_ffd as FE
    import fem_joint as FJ
    import ffd_geometry_correction as F
    inp = os.path.join(inputs, f"neohookean__{obj}")
    run = os.path.join(runs, f"neohookean__{obj}__{video}__sam3d_ffd")
    cam = json.load(open(os.path.join(inp, "camera.json"))); meta = json.load(open(os.path.join(inp, "metadata.json")))
    Hc, Wc = cam["height"], cam["width"]
    cams = {ci: (np.array(c["intrinsics"], float), np.array(c["c2w"], float)[0]) for ci, c in enumerate(cam["cameras"])}
    K, c2w = cams[ref_cam]; w2c = np.linalg.inv(c2w)
    to_cam = lambda X: X @ w2c[:3, :3].T + w2c[:3, 3]
    surf_gt = [F.read_ply_xyz(p) for p in sorted(glob.glob(os.path.join(inp, "surf_*.ply")))]
    T = len(surf_gt)
    z_ground = float(meta["boundary_conditions"][0]["point"][2]); gravity = tuple(meta.get("gravity", FJ.ORIG["gravity"]))
    Gc0 = to_cam(surf_gt[0]); L = float(np.linalg.norm(Gc0.max(0) - Gc0.min(0)))
    Ic = to_cam(F.read_ply_xyz(os.path.join(init_root, f"monophysics__neohookean__{obj}", "init_aligned_world.ply")))
    mesh = FE.voxel_tet_mesh(Ic, float(np.linalg.norm(Ic.max(0) - Ic.min(0))) / nv, sub=sub)       # 和 run_fem_pipeline.py 里完全一样的建网格方式
    idx, w = FE.embed(Ic[FE.surface_idx(Ic)], mesh)
    prob = FJ.JointProblem(mesh["nodes"], mesh["tets"], idx, w, c2w, K, z_ground, seed=2, gravity=gravity, contact=dict(FJ.CONTACT), tet_w=mesh["tet_w"])
    p = json.load(open(os.path.join(run, "params.json")))
    E0, nu0 = 10.0 ** FJ.ORIG["init_log10E"], FJ.ORIG["init_nu"]
    xb, _ = prob.rollout(1.0, np.zeros((8, 3)), 2, E0, nu0, np.zeros(3), T)
    xa, _ = prob.rollout(p["s"], np.array(p["D"]), p["n"], p["E"], p["nu"], np.array(p["v0"]), T)
    before = np.stack([prob.surface(x) for x in xb]).astype(np.float32); after = np.stack([prob.surface(x) for x in xa]).astype(np.float32)
    # 核对：和那次运行存下来的几帧比
    chk = [float(np.abs(after[int(os.path.basename(f)[4:7])] - F.read_ply_xyz(f)).max()) / L for f in sorted(glob.glob(os.path.join(run, "frames", "est_*.ply")))]
    eval_cams = [ci for ci in cams if ci != ref_cam]

    def read_mask(ci, k):
        fp = os.path.join(inp, "masks", f"{ci:03d}_{k:03d}.png")
        if not os.path.exists(fp) or os.path.getsize(fp) < 100:
            return None
        m = np.array(Image.open(fp)); return (m[..., 0] if m.ndim == 3 else m) > 127

    def held_out_iou(S):
        v = []
        for ci in eval_cams:
            Kc, wc = cams[ci][0], np.linalg.inv(cams[ci][1])
            for k in range(N_TRAIN):
                mg = read_mask(ci, k)
                if mg is not None:
                    me = FE.render_mask(FE.project_np(S[k], Kc, wc), (Hc, Wc)); v.append((me & mg).sum() / max((me | mg).sum(), 1))
        return float(np.mean(v))

    traj = lambda S: float(np.mean([100 * FE.chamfer(S[k][::2], surf_gt[k][::2]) / L for k in range(N_TRAIN)]))
    return dict(obj=obj, before=before, after=after, check_max_rel=max(chk) if chk else float("nan"), L=L,
                num=dict(E_true=meta["youngs_modulus"], nu_true=meta["poisson_ratio"], E_before=E0, nu_before=nu0, E_after=p["E"], nu_after=p["nu"], s_after=p["s"],
                         iou_before=held_out_iou(before), iou_after=held_out_iou(after), traj_before=traj(before), traj_after=traj(after)))


# ----------------------------------------------------------------------------- 渲染
def render_sim(P, K, w2c, color, obs_mask=None, r=7):
    """把表面点画成带明暗的实体（深度缓冲 + 屏幕空间法线），白底；再叠上原视频里物体的轮廓。返回 PANEL×PANEL×3 uint8。"""
    size = NATIVE * SS
    Xc = P.astype(np.float64) @ w2c[:3, :3].T + w2c[:3, 3]
    z = Xc[:, 2]; ok = z > 1e-6
    u = np.where(ok, (K[0, 0] * Xc[:, 0] / np.where(ok, z, 1) + K[0, 2]) * SS, -1e9); v = np.where(ok, (K[1, 1] * Xc[:, 1] / np.where(ok, z, 1) + K[1, 2]) * SS, -1e9)
    ok &= (np.abs(u) < 4 * size) & (np.abs(v) < 4 * size)
    depth = np.zeros((size, size), np.float32)
    for i in np.argsort(-z):                      # 从远到近画圆片，近的盖住远的
        if ok[i]:
            cv2.circle(depth, (int(round(u[i])), int(round(v[i]))), r, float(z[i]), -1)
    valid = depth > 0
    img = np.full((size, size, 3), 255, np.uint8)
    if valid.any():
        m = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        ff = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0); cv2.floodFill(ff, None, (0, 0), 2)
        m = (m > 0) | (ff[1:-1, 1:-1] == 0)       # 填掉内部的洞
        wv = valid.astype(np.float32)
        den = cv2.GaussianBlur(wv, (0, 0), 2.6 * r); num = cv2.GaussianBlur(depth, (0, 0), 2.6 * r)
        den2 = cv2.GaussianBlur(wv, (0, 0), 8.0 * r); num2 = cv2.GaussianBlur(depth, (0, 0), 8.0 * r)
        d = np.where(den > 1e-3, num / np.maximum(den, 1e-3), num2 / np.maximum(den2, 1e-6))        # 平滑后的深度图（只用来算明暗，轮廓不受影响）
        gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3, scale=0.125); gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
        zz = np.maximum(d, 1e-6)
        nx, ny = gx * K[0, 0] * SS / zz, gy * K[1, 1] * SS / zz          # 朝向相机的法线 ∝ (∂z/∂x, ∂z/∂y, −1)，相机坐标 x 右、y 下、z 前
        nn = np.sqrt(nx * nx + ny * ny + 1.0)
        lam = np.clip((nx * -0.42 + ny * -0.58 + 0.70) / nn, 0, 1)       # 光从左上前方来
        shade = (0.52 + 0.56 * lam)[..., None]
        rgb = np.clip(np.array(color, np.float32)[None, None] * shade, 0, 255).astype(np.uint8)
        img[m] = rgb[m]
    if obs_mask is not None and obs_mask.any():
        big = cv2.resize(obs_mask.astype(np.uint8) * 255, (size, size), interpolation=cv2.INTER_LINEAR) > 127
        cs, _ = cv2.findContours(big.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.polylines(img, cs, True, (30, 30, 30), 4, cv2.LINE_AA)
    return cv2.resize(img, (PANEL, PANEL), interpolation=cv2.INTER_AREA)


def fonts():
    cand = sorted(glob.glob("/usr/share/fonts/**/NotoSansCJK-*.ttc", recursive=True)) + sorted(glob.glob("/System/Library/Fonts/PingFang.ttc"))
    pick = lambda name: next((c for c in cand if name in c), cand[0] if cand else None)
    reg, bold = pick("Regular"), pick("Bold") or pick("Medium") or pick("Regular")
    if reg is None:
        raise SystemExit("找不到中文字体（Noto Sans CJK）")
    f = lambda path, size: ImageFont.truetype(path, size, index=2 if "Noto" in path else 0)
    return dict(title=f(bold, 44), h=f(bold, 30), sub=f(reg, 19), body=f(reg, 22), small=f(reg, 18), num=f(reg, 21), big=f(bold, 56), mid=f(reg, 30), v=f(reg, 20))


def fmt_E(x):
    m, e = f"{x:.1e}".split("e"); return f"{m}e{int(e)}"


def static_layer(obj, i, n, num, fs):
    """一个物体那一段里不变的部分：标题、表头、左边的数值表。"""
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    heads = (("原视频", "MonoPhysics 数据集（MPM 仿的）", INK), ("辨识前", "SAM 3D 几何 + 初始参数，FEM 仿真", C_BEFORE), ("辨识后", "尺度 + FFD + E、ν、初速度一起调，FEM 仿真", C_AFTER))
    for x, (t, s, c) in zip(COL_X, heads):
        d.text((x + 2, 14), t, font=fs["h"], fill=c); d.text((x + 2 + d.textlength(t, font=fs["h"]) + 14, 26), s, font=fs["sub"], fill=MUTED)
        for y in ROW_Y:
            d.rectangle((x - 1, y - 1, x + PANEL, y + PANEL), outline=(205, 205, 200), width=1)
    for y, label in zip(ROW_Y, ("训练用的相机", "留出的相机·没参与训练")):
        for j, ch in enumerate(label):
            d.text((385 - d.textlength(ch, font=fs["v"]) / 2, y + 8 + j * 24), ch, font=fs["v"], fill=MUTED)
    d.text((30, 18), f"{i + 1} / {n}", font=fs["sub"], fill=MUTED)
    d.text((30, 92), obj.split("_")[0].capitalize(), font=fs["title"], fill=INK); d.text((32, 150), obj, font=fs["small"], fill=MUTED)
    y0, xs = 214, (30, 158, 232, 306)
    for x, (t, c) in zip(xs[1:], (("真值", INK), ("辨识前", C_BEFORE), ("辨识后", C_AFTER))):
        d.text((x, y0), t, font=fs["small"], fill=c)
    d.line((30, y0 + 30, 366, y0 + 30), fill=(190, 190, 186), width=1)
    rows = (("E（Pa）", fmt_E(num["E_true"]), fmt_E(num["E_before"]), fmt_E(num["E_after"])), ("ν", f"{num['nu_true']:.2f}", f"{num['nu_before']:.2f}", f"{num['nu_after']:.2f}"),
            ("尺度偏差", "", f"{num['scale_before']:.1f}%", f"{num['scale_after']:.1f}%"), ("轨迹误差", "", f"{num['traj_before']:.1f}%", f"{num['traj_after']:.1f}%"),
            ("留出视角 IoU", "", f"{num['iou_before']:.2f}", f"{num['iou_after']:.2f}"))
    for r, row in enumerate(rows):
        y = y0 + 44 + r * 40
        d.text((xs[0], y), row[0], font=fs["small"], fill=INK)
        for x, t, c in zip(xs[1:], row[1:], (INK, C_BEFORE, C_AFTER)):
            d.text((x, y - 2), t, font=fs["num"], fill=c)
    y = y0 + 44 + len(rows) * 40 + 16
    notes = ["尺度偏差：几何还要再缩放多少", "才对得上真值", "轨迹误差、IoU：只算前 16 帧", "IoU：另外 11 个相机的平均"]
    for t in notes:
        d.text((30, y), t, font=fs["small"], fill=MUTED); y += 26
    y += 14
    if num["iou_after"] < num["iou_before"]:
        d.text((30, y), "这个物体没做好：", font=fs["body"], fill=C_BAD); d.text((30, y + 30), "辨识后留出视角反而更差", font=fs["body"], fill=C_BAD)
    d.line((30, 846, 58, 846), fill=(30, 30, 30), width=3); d.text((66, 834), "黑线：原视频里物体的轮廓", font=fs["small"], fill=INK)
    d.text((30, 1036), "慢放，约 0.3 倍速", font=fs["small"], fill=MUTED)
    return np.array(im)


def timeline(img, k, T, fs):
    im = Image.fromarray(img[880:1030, 20:380]); d = ImageDraw.Draw(im)
    d.text((10, 6), f"第 {k} 帧", font=fs["mid"], fill=INK)
    d.text((10 + d.textlength(f"第 {k} 帧", font=fs["mid"]) + 12, 16), f"t = {k / 20:.2f} s", font=fs["small"], fill=MUTED)
    for j in range(T):
        x = 10 + j * 14; c = (60, 60, 60) if j < N_TRAIN else (176, 176, 170)
        if j == k:
            d.rectangle((x - 1, 56, x + 11, 86), fill=C_AFTER)
        else:
            d.rectangle((x, 62, x + 10, 80), fill=c)
    d.text((10, 96), "深色：训练用的帧", font=fs["small"], fill=(60, 60, 60)); d.text((10, 120), "浅色：之后的帧（没参与训练）", font=fs["small"], fill=(130, 130, 124))
    img[880:1030, 20:380] = np.array(im)


def object_frames(obj, i, n, sim, num, frame_path, mask_path, cams, fs, show_cams=(0, 6), only=None):
    """一个物体的 24 张完整画面（每个数据帧一张）。only 给定时只画那几帧（先看几张静帧用）。"""
    base = static_layer(obj, i, n, num, fs); out = {}
    T = len(sim["before"])
    for k in (range(T) if only is None else only):
        img = base.copy()
        for y, ci in zip(ROW_Y, show_cams):
            K, w2c = cams[ci][0], np.linalg.inv(cams[ci][1])
            src = cv2.cvtColor(cv2.imread(frame_path(obj, ci, k), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            mp = mask_path(obj, ci, k); mk = None
            if os.path.exists(mp) and os.path.getsize(mp) > 100:
                mk = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 127
            img[y:y + PANEL, COL_X[0]:COL_X[0] + PANEL] = cv2.resize(src, (PANEL, PANEL), interpolation=cv2.INTER_AREA)
            img[y:y + PANEL, COL_X[1]:COL_X[1] + PANEL] = render_sim(sim["before"][k], K, w2c, S_BEFORE, mk)
            img[y:y + PANEL, COL_X[2]:COL_X[2] + PANEL] = render_sim(sim["after"][k], K, w2c, S_AFTER, mk)
        timeline(img, k, T, fs)
        out[k] = img
    return out


def title_card(fs):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    d.text((160, 300), "几何-物理联合辨识", font=fs["big"], fill=INK)
    d.text((160, 392), "原视频 · 辨识前 · 辨识后", font=fs["title"], fill=MUTED)
    lines = ["FEM + 四面体网格，不用粒子和 MPM", "每个物体只用 1 个相机、前 16 帧的掩码", "5 个 neo-Hookean 物体，MonoPhysics 数据集的视频", "第 16 帧之后和另一个相机都没参与训练，只用来看结果"]
    for j, t in enumerate(lines):
        d.text((164, 520 + j * 52), t, font=fs["mid"], fill=INK)
    return np.array(im)


def summary_card(nums, fs):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    d.text((160, 120), "汇总：辨识前 → 辨识后", font=fs["big"], fill=INK)
    xs = (164, 640, 1000, 1330, 1620); y = 270
    for x, t in zip(xs, ("物体", "尺度偏差", "轨迹误差", "留出视角 IoU", "E 差多少倍")):
        d.text((x, y), t, font=fs["mid"], fill=MUTED)
    d.line((160, y + 52, 1780, y + 52), fill=(190, 190, 186), width=2)
    for r, (obj, nm) in enumerate(nums.items()):
        yy = y + 78 + r * 70; bad = nm["iou_after"] < nm["iou_before"]
        d.text((xs[0], yy), obj, font=fs["mid"], fill=C_BAD if bad else INK)
        ratio = max(nm["E_after"] / nm["E_true"], nm["E_true"] / nm["E_after"])
        for x, t in zip(xs[1:], (f"{nm['scale_before']:.1f}% → {nm['scale_after']:.1f}%", f"{nm['traj_before']:.1f}% → {nm['traj_after']:.1f}%", f"{nm['iou_before']:.2f} → {nm['iou_after']:.2f}", f"{ratio:.1f} 倍")):
            d.text((x, yy), t, font=fs["mid"], fill=C_BAD if bad else INK)
    yy = y + 78 + len(nums) * 70 + 40
    for j, t in enumerate(("辨识前：SAM 3D 几何 + 初始参数（E = 1e5 Pa，ν = 0.25，初速度 0）", "辨识后：尺度 + FFD + E、ν、初速度一起调；“E 差多少倍”是辨识后的 E 和真值之比", "红色：辨识后留出视角反而更差的物体")):
        d.text((164, yy + j * 44), t, font=fs["body"], fill=C_BAD if j == 2 else MUTED)
    return np.array(im)


# ----------------------------------------------------------------------------- 编码
def write_scene(path, frames):
    """frames：一串 H×W×3 uint8。按 6 帧/秒送进 ffmpeg，输出 30 fps；先写临时文件，成功了再改名。"""
    tmp = path[:-4] + ".part.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-framerate", str(FPS_IN), "-i", "-",
                          "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed on {path}")
    os.replace(tmp, path)


def concat(paths, out):
    lst = out[:-4] + ".list.txt"
    open(lst, "w").write("".join(f"file '{os.path.abspath(p)}'\n" for p in paths))
    tmp = out[:-4] + ".part.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", "-movflags", "+faststart", tmp], check=True)
    os.replace(tmp, out); os.remove(lst)


def play_order(T):
    return [0] * 9 + list(range(T)) + [T - 1] * 6 + list(range(T)) + [T - 1] * 9      # 停一下 → 放一遍 → 停 → 再放一遍 → 停


def load_cams(inputs, obj):
    cam = json.load(open(os.path.join(inputs, f"neohookean__{obj}", "camera.json")))
    return {ci: (np.array(c["intrinsics"], float), np.array(c["c2w"], float)[0]) for ci, c in enumerate(cam["cameras"])}


def add_table_numbers(num, obj, metrics_csv, video="dataset"):
    import pandas as pd
    pm = pd.read_csv(metrics_csv); pm = pm[(pm.object == f"neohookean__{obj}") & (pm.video == video)].set_index("setting")
    num["scale_before"] = 100 * abs(float(pm.loc["sam3d_none", "s_align"]) - 1); num["scale_after"] = 100 * abs(float(pm.loc["sam3d_ffd", "s_align"]) - 1)
    num["iou_after_table"], num["traj_after_table"] = float(pm.loc["sam3d_ffd", "iou_novel_train"]), float(pm.loc["sam3d_ffd", "cd_traj_train"])
    return num


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--init_root", required=True)
    ap.add_argument("--mono_root", default=None, help="数据集根目录（用里面的 neohookean/<物体>/images/）")
    ap.add_argument("--frames_dir", default=None, help="或者：只含 <物体>/<相机>_<帧>.png 的目录")
    ap.add_argument("--metrics", required=True); ap.add_argument("--out", default="fem_comparison.mp4"); ap.add_argument("--work", default=None)
    a = ap.parse_args()
    ex = os.path.expanduser
    work = ex(a.work) if a.work else os.path.join(os.path.dirname(os.path.abspath(ex(a.out))), "video_scenes"); os.makedirs(work, exist_ok=True)
    frame_path = (lambda o, ci, k: os.path.join(ex(a.mono_root), "neohookean", o, "images", f"{ci:03d}_{k:03d}.png")) if a.mono_root else (lambda o, ci, k: os.path.join(ex(a.frames_dir), o, f"{ci:03d}_{k:03d}.png"))
    mask_path = lambda o, ci, k: os.path.join(ex(a.inputs), f"neohookean__{o}", "masks", f"{ci:03d}_{k:03d}.png")
    fs = fonts(); scenes, nums = [os.path.join(work, "scene_00_title.mp4")], {}
    write_scene(scenes[0], [title_card(fs)] * (4 * FPS_IN))
    for i, obj in enumerate(OBJS):
        sim = simulate(obj, ex(a.inputs), ex(a.runs), ex(a.init_root))
        nums[obj] = add_table_numbers(sim["num"], obj, ex(a.metrics))
        print(obj, "和存下来的帧最大相差（÷对角线）", f"{sim['check_max_rel']:.2e}", {k: round(v, 3) for k, v in nums[obj].items() if k.startswith(("iou", "traj", "scale"))}, flush=True)
        fr = object_frames(obj, i, len(OBJS), sim, nums[obj], frame_path, mask_path, load_cams(ex(a.inputs), obj), fs)
        scenes.append(os.path.join(work, f"scene_{i + 1:02d}_{obj}.mp4")); write_scene(scenes[-1], (fr[k] for k in play_order(len(fr))))
    scenes.append(os.path.join(work, "scene_99_summary.mp4")); write_scene(scenes[-1], [summary_card(nums, fs)] * (7 * FPS_IN))
    concat(scenes, ex(a.out)); print("saved", a.out)


if __name__ == "__main__":
    main()
