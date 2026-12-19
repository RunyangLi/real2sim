#!/usr/bin/env python3
"""对比视频：原视频 / FEM / MPM / MPM + 光流，每个物体一段。

四列：
  原视频              数据集的 RGB 帧
  FEM · 轮廓          之前的结果（可微 FEM，只用轮廓损失）
  MPM · 轮廓          动力学换成 MPM
  MPM · 轮廓 + 光流    再加光流损失
两行：训练用的相机（相机 0）和一个留出的相机（相机 6）。仿真那三列上的黑线是原视频里物体的轮廓（数据集掩码）。
两部分：先是 SAM 3D 重建的几何（尺度 + FFD + 物理一起调），再是真值几何（只辨识物理）。

仿真那三列不是存下来的画面：是拿那次运行存下来的参数（params.json）按同样的方式重建问题、重新仿一遍全部 24 帧，
再和那次运行存下来的 5 帧核对（打印最大相差）。每列下面的数直接取自那次运行的 metrics.json。
数据是 20 fps、24 帧；视频按 6 帧/秒慢放。

用法：
  # 1) 重新仿真：每个物体 6 次（2 种几何 × 3 种做法），存到 <work>/sim/。可以用 --objs 一次只跑一个物体
  python make_mpm_comparison_video.py --stage sim --inputs <fem_inputs> --init_root <ffd_sam3d> \\
      --fem_runs <fem_pipeline> --mpm_sil <mpm_sil> --mpm_flow <mpm_flow> --work <工作目录>
  # 2) 出视频（--stage stills 先看几张静帧）
  python make_mpm_comparison_video.py --stage video --inputs ... --fem_runs ... --mpm_sil ... --mpm_flow ... --work <工作目录> \\
      --frames_dir <只含 物体/相机_帧.png 的目录>（或 --mono_root <数据集根目录>） --out mpm_comparison.mp4
需要：jax、taichi、opencv-python、pillow、ffmpeg，以及一个中文字体（默认找 Noto Sans CJK）。
"""
import argparse, glob, json, os, sys

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import make_comparison_video as MC      # 用它的编码、拼接、读相机这几个函数

W, H, PANEL = MC.W, MC.H, 400
COL_X, ROW_Y = (276, 688, 1100, 1512), (96, 508)
BG, INK, MUTED = MC.BG, MC.INK, MC.MUTED
# 键、列标题、文字颜色、实体底色
METHODS = (("fem", "FEM · 轮廓", (52, 98, 164), (112, 152, 208)),
           ("mpm_sil", "MPM · 轮廓", (190, 104, 24), (238, 150, 62)),
           ("mpm_flow", "MPM · 轮廓 + 光流", (30, 122, 94), (98, 186, 152)))
SETTINGS = (("sam3d_ffd", "一、SAM 3D 重建的几何", "尺度 + FFD + 物理一起调"), ("gt_none", "二、真值几何", "只辨识 E、ν、初速度"))
OBJS = MC.OBJS
N_TRAIN, FPS_IN = 16, MC.FPS_IN


# ----------------------------------------------------------------------------- 仿真
def simulate_run(inp, init_ply, run, sim, n_particles=8000, sub=3):
    """按 run_fem_pipeline.py 里同样的方式重建那次运行的问题，用 params.json 仿出全部帧。返回（T×N×3 世界坐标，和存下来的帧的最大相差 ÷ 对角线，子步数）。"""
    import fem_ffd as FE
    import fem_joint as FJ
    import ffd_geometry_correction as F
    p = json.load(open(os.path.join(run, "params.json"))); mt = json.load(open(os.path.join(run, "metrics.json")))
    cam = json.load(open(os.path.join(inp, "camera.json"))); meta = json.load(open(os.path.join(inp, "metadata.json")))
    cams = {ci: (np.array(c["intrinsics"], float), np.array(c["c2w"], float)[0]) for ci, c in enumerate(cam["cameras"])}
    K, c2w = cams[p["_meta"]["ref_cam"]]; w2c = np.linalg.inv(c2w)
    to_cam = lambda X: X @ w2c[:3, :3].T + w2c[:3, 3]
    T = len(glob.glob(os.path.join(inp, "surf_*.ply")))
    Gc0 = to_cam(F.read_ply_xyz(os.path.join(inp, "surf_000.ply"))); L = float(np.linalg.norm(Gc0.max(0) - Gc0.min(0)))
    z_ground = float(meta["boundary_conditions"][0]["point"][2]); gravity = tuple(meta.get("gravity", FJ.ORIG["gravity"]))
    nv, contact = p["_meta"]["nv"], p["_meta"]["contact"]
    if sim == "mpm":
        import mpm_joint as MJ
        Problem = MJ.MPMProblem
    else:
        Problem = FJ.JointProblem
    if p["_meta"]["geom"] == "gt":
        vol0 = to_cam(F.read_ply_xyz(os.path.join(inp, "vol_000.ply")))
        mesh = FE.voxel_tet_mesh(vol0, L / nv, close=0, fill=False, sub=sub)
        idx, w = FE.embed(Gc0, mesh)
        kw = dict(mat=MJ.material_points(mesh, n_particles, pts=vol0, volume=meta["total_volume"])) if sim == "mpm" else {}
    else:
        Ic = to_cam(F.read_ply_xyz(init_ply))
        mesh = FE.voxel_tet_mesh(Ic, float(np.linalg.norm(Ic.max(0) - Ic.min(0))) / nv, sub=sub)
        idx, w = FE.embed(Ic[FE.surface_idx(Ic)], mesh)
        kw = dict(mat=MJ.material_points(mesh, n_particles)) if sim == "mpm" else {}
    prob = Problem(mesh["nodes"], mesh["tets"], idx, w, c2w, K, z_ground, seed=2, gravity=gravity, contact=contact, tet_w=mesh["tet_w"], **kw)
    args = (p["s"], np.array(p["D"]), p["n"], p["E"], p["nu"], np.array(p["v0"]), T)
    xs, ns = prob.rollout(*args, n_sub=int(mt["n_sub_final"])) if sim == "mpm" else prob.rollout(*args)
    S = np.stack([prob.frame_surface(x) for x in xs]).astype(np.float32)
    chk = [float(np.abs(S[int(os.path.basename(f)[4:7])] - F.read_ply_xyz(f)).max()) / L for f in sorted(glob.glob(os.path.join(run, "frames", "est_*.ply")))]
    return S, (max(chk) if chk else float("nan")), int(ns)


def run_dir(a, key, obj, setting):
    root = dict(fem=a.fem_runs, mpm_sil=a.mpm_sil, mpm_flow=a.mpm_flow)[key]
    return os.path.join(os.path.expanduser(root), f"neohookean__{obj}__dataset__{setting}")


def stage_sim(a, work):
    os.makedirs(os.path.join(work, "sim"), exist_ok=True)
    ex = os.path.expanduser
    for obj in a.objs:
        for setting, _, _ in SETTINGS:
            for key, _, _, _ in METHODS:
                out = os.path.join(work, "sim", f"{obj}__{setting}__{key}.npz")
                if os.path.exists(out):
                    continue
                S, chk, ns = simulate_run(os.path.join(ex(a.inputs), f"neohookean__{obj}"), os.path.join(ex(a.init_root), f"monophysics__neohookean__{obj}", "init_aligned_world.ply"),
                                          run_dir(a, key, obj, setting), "fem" if key == "fem" else "mpm")
                np.savez_compressed(out[:-4] + ".part.npz", S=S, check=chk, n_sub=ns); os.replace(out[:-4] + ".part.npz", out)
                print(f"{obj} {setting} {key}: {S.shape[0]} 帧 × {S.shape[1]} 点，子步 {ns}，和存下来的帧最大相差（÷对角线）{chk:.2e}", flush=True)


# ----------------------------------------------------------------------------- 渲染
def render(P, K, w2c, color, obs_mask=None, r=7, native=512, ss=2, q=4):
    """把表面点画成带明暗的实体，白底，再叠上原视频里物体的轮廓。做法和 make_comparison_video.render_sim 一样，只是算明暗用的平滑放到 1/4 分辨率上做（快很多）。"""
    size = native * ss
    Xc = P.astype(np.float64) @ w2c[:3, :3].T + w2c[:3, 3]
    z = Xc[:, 2]; ok = np.isfinite(z) & (z > 1e-6)
    zs = np.where(ok, z, 1.0)
    u = np.where(ok, (K[0, 0] * Xc[:, 0] / zs + K[0, 2]) * ss, -1e9); v = np.where(ok, (K[1, 1] * Xc[:, 1] / zs + K[1, 2]) * ss, -1e9)
    ok &= (np.abs(u) < 4 * size) & (np.abs(v) < 4 * size)
    depth = np.zeros((size, size), np.float32)
    for i in np.argsort(-zs):                     # 从远到近画圆片，近的盖住远的
        if ok[i]:
            cv2.circle(depth, (int(round(u[i])), int(round(v[i]))), r, float(z[i]), -1)
    valid = depth > 0
    img = np.full((size, size, 3), 255, np.uint8)
    if valid.any():
        m = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        ff = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0); cv2.floodFill(ff, None, (0, 0), 2)
        m = (m > 0) | (ff[1:-1, 1:-1] == 0)       # 填掉内部的洞
        sq = size // q
        wv = cv2.resize(valid.astype(np.float32), (sq, sq), interpolation=cv2.INTER_AREA); dp = cv2.resize(depth, (sq, sq), interpolation=cv2.INTER_AREA)
        den = cv2.GaussianBlur(wv, (0, 0), 2.6 * r / q); num = cv2.GaussianBlur(dp, (0, 0), 2.6 * r / q)
        den2 = cv2.GaussianBlur(wv, (0, 0), 8.0 * r / q); num2 = cv2.GaussianBlur(dp, (0, 0), 8.0 * r / q)
        d = np.where(den > 1e-3, num / np.maximum(den, 1e-3), num2 / np.maximum(den2, 1e-6))        # 平滑后的深度图（只用来算明暗，轮廓不受影响）
        gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3, scale=0.125) / q; gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3, scale=0.125) / q
        zz = np.maximum(d, 1e-6)
        nx, ny = gx * K[0, 0] * ss / zz, gy * K[1, 1] * ss / zz          # 朝向相机的法线 ∝ (∂z/∂x, ∂z/∂y, −1)
        lam = np.clip((nx * -0.42 + ny * -0.58 + 0.70) / np.sqrt(nx * nx + ny * ny + 1.0), 0, 1)       # 光从左上前方来
        shade = cv2.resize((0.52 + 0.56 * lam).astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)[..., None]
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
    return dict(title=f(bold, 42), h=f(bold, 28), part=f(bold, 22), sub=f(reg, 18), body=f(reg, 20), small=f(reg, 17), tiny=f(reg, 15), num=f(reg, 19),
                big=f(bold, 56), mid=f(reg, 30), midb=f(bold, 32), v=f(reg, 19), cell=f(reg, 27))


def fmt_ratio(x):
    return f"{x:.2f}" if x < 10 else f"{x:.0f}"


def static_layer(si, obj, i, n, mets, fs):
    """一个物体那一段里不变的部分：左边的说明、四列的标题、每列下面的数。mets：{方法: metrics.json}。"""
    setting, part, part_sub = SETTINGS[si]
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    m0 = mets["fem"]
    heads = (("原视频", INK),) + tuple((t, c) for _, t, c, _ in METHODS)
    for x, (t, c) in zip(COL_X, heads):
        d.text((x + 2, 44), t, font=fs["h"], fill=c)
        for y in ROW_Y:
            d.rectangle((x - 1, y - 1, x + PANEL, y + PANEL), outline=(205, 205, 200), width=1)
    d.text((COL_X[0] + 2 + d.textlength("原视频", font=fs["h"]) + 12, 54), "MonoPhysics 数据集", font=fs["sub"], fill=MUTED)
    for y, label in zip(ROW_Y, ("训练用的相机", "留出的相机·没参与训练")):
        for j, ch in enumerate(label):
            d.text((263 - d.textlength(ch, font=fs["v"]) / 2, y + 6 + j * 23), ch, font=fs["v"], fill=MUTED)
    # 左边
    d.text((20, 14), part, font=fs["part"], fill=INK); d.text((20, 46), part_sub, font=fs["small"], fill=MUTED)
    d.text((20, 118), obj.split("_")[0].capitalize(), font=fs["title"], fill=INK); d.text((21, 174), obj, font=fs["tiny"], fill=MUTED)
    d.text((20, 206), f"第 {i + 1} 个，共 {n} 个", font=fs["small"], fill=MUTED)
    d.text((20, 262), "真值", font=fs["small"], fill=MUTED)
    d.text((20, 288), f"E  {MC.fmt_E(m0['E_true'])} Pa", font=fs["body"], fill=INK); d.text((20, 318), f"ν  {m0['nu_true']:.2f}", font=fs["body"], fill=INK)
    d.line((20, 592, 48, 592), fill=(30, 30, 30), width=3); d.text((56, 580), "黑线：原视频里", font=fs["small"], fill=INK); d.text((56, 604), "物体的轮廓", font=fs["small"], fill=INK)
    y = 660
    for t in ("每列下面的数：", "误差和 IoU 写成", "“前 16 帧 / 之后 8 帧”", "轨迹误差的单位是", "包围盒对角线的 %", "留出视角 IoU 是", "另外 11 个相机的平均"):
        d.text((20, y), t, font=fs["small"], fill=MUTED); y += 25
    d.text((20, 1040), "慢放，约 0.3 倍速", font=fs["small"], fill=MUTED)
    # 每列下面的数
    for x, (key, _, c, _) in zip(COL_X[1:], METHODS):
        m = mets[key]; ratio = m["E_fit"] / m["E_true"]
        rows = [f"E  {MC.fmt_E(m['E_fit'])} Pa，真值的 {fmt_ratio(ratio)} 倍", f"ν  {m['nu_fit']:.2f}",
                f"轨迹误差  {m['cd_traj_train']:.1f}% / {m['cd_traj_future']:.1f}%", f"留出视角 IoU  {m['iou_novel_train']:.2f} / {m['iou_novel_future']:.2f}"]
        if setting.startswith("sam3d"):
            rows.append(f"拟合后的几何尺度还差  {100 * abs(m['s_align'] - 1):.1f}%")
        for j, t in enumerate(rows):
            d.text((x + 2, 918 + j * 30), t, font=fs["num"], fill=c if j == 0 else INK)
    return np.array(im)


def timeline(img, k, T, fs):
    x0, y0, x1, y1 = 14, 372, 258, 548
    im = Image.fromarray(img[y0:y1, x0:x1]); d = ImageDraw.Draw(im)
    d.text((6, 4), f"第 {k} 帧", font=fs["mid"], fill=INK)
    d.text((6 + d.textlength(f"第 {k} 帧", font=fs["mid"]) + 10, 16), f"t = {k / 20:.2f} s", font=fs["small"], fill=MUTED)
    for j in range(T):
        x = 6 + j * 9.6; c = (60, 60, 60) if j < N_TRAIN else (176, 176, 170)
        if j == k:
            d.rectangle((x - 1, 54, x + 8, 86), fill=(214, 60, 48))
        else:
            d.rectangle((x, 60, x + 7, 80), fill=c)
    d.text((6, 96), "深色：训练用的帧", font=fs["small"], fill=(60, 60, 60)); d.text((6, 120), "浅色：之后的帧，", font=fs["small"], fill=(130, 130, 124)); d.text((6, 144), "没参与训练", font=fs["small"], fill=(130, 130, 124))
    img[y0:y1, x0:x1] = np.array(im)


def object_frames(si, obj, i, n, sims, mets, frame_path, mask_path, cams, fs, show_cams=(0, 6), only=None):
    """一个物体的 24 张完整画面（每个数据帧一张）。only 给定时只画那几帧。"""
    base = static_layer(si, obj, i, n, mets, fs); out = {}
    T = len(sims["fem"])
    for k in (range(T) if only is None else only):
        img = base.copy()
        for y, ci in zip(ROW_Y, show_cams):
            K, w2c = cams[ci][0], np.linalg.inv(cams[ci][1])
            src = cv2.cvtColor(cv2.imread(frame_path(obj, ci, k), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            mp = mask_path(obj, ci, k); mk = None
            if os.path.exists(mp) and os.path.getsize(mp) > 100:
                mk = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 127
            img[y:y + PANEL, COL_X[0]:COL_X[0] + PANEL] = cv2.resize(src, (PANEL, PANEL), interpolation=cv2.INTER_AREA)
            for x, (key, _, _, solid) in zip(COL_X[1:], METHODS):
                img[y:y + PANEL, x:x + PANEL] = render(sims[key][k], K, w2c, solid, mk)
        timeline(img, k, T, fs)
        out[k] = img
    return out


def title_card(fs):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    d.text((160, 270), "几何-物理联合辨识", font=fs["big"], fill=INK)
    d.text((160, 362), "原视频 · FEM · MPM · MPM + 光流", font=fs["title"], fill=MUTED)
    lines = ["几何都是四面体网格的节点 + 整体尺度 + FFD；变的是动力学（FEM 或 MPM）和损失（加不加光流）", "每次辨识只用 1 个相机、前 16 帧",
             "5 个 neo-Hookean 物体，MonoPhysics 数据集的视频", "第 16 帧之后和另一个相机都没参与训练，只用来看结果"]
    for j, t in enumerate(lines):
        d.text((164, 500 + j * 52), t, font=fs["mid"], fill=INK)
    return np.array(im)


def part_card(si, fs):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    d.text((160, 400), SETTINGS[si][1], font=fs["big"], fill=INK); d.text((164, 500), SETTINGS[si][2], font=fs["mid"], fill=MUTED)
    if si == 0:
        d.text((164, 570), "几何的起点是 SAM 3D 从一张图重建的结果，有误差", font=fs["mid"], fill=MUTED)
    else:
        d.text((164, 570), "几何用数据集的真值，剩下的差别只来自动力学和损失", font=fs["mid"], fill=MUTED)
    return np.array(im)


def summary_card(allm, fs):
    """allm：{设置: {物体: {方法: metrics}}}。两种几何 × 三种做法，5 个物体的中位数。"""
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    d.text((120, 70), "汇总：5 个物体的中位数", font=fs["big"], fill=INK)
    xs = (124, 560, 900, 1210, 1520); y = 190
    for x, t in zip(xs, ("", "E 差多少倍", "轨迹误差，之后 8 帧", "留出视角 IoU，之后", "留出视角 IoU，前 16 帧")):
        d.text((x, y), t, font=fs["cell"], fill=MUTED)
    y += 50
    for si, (setting, part, sub) in enumerate(SETTINGS):
        d.line((120, y, 1840, y), fill=(190, 190, 186), width=2)
        d.text((124, y + 14), part[2:] + "（" + sub + "）", font=fs["midb"], fill=INK); y += 70
        for key, title, c, _ in METHODS:
            ms = [allm[setting][o][key] for o in OBJS]
            med = lambda f: float(np.median([f(m) for m in ms]))
            vals = (f"{10 ** med(lambda m: abs(np.log10(m['E_fit'] / m['E_true']))):.2f} 倍", f"{med(lambda m: m['cd_traj_future']):.1f}%",
                    f"{med(lambda m: m['iou_novel_future']):.2f}", f"{med(lambda m: m['iou_novel_train']):.2f}")
            d.text((xs[0] + 30, y), title, font=fs["mid"], fill=c)
            for x, t in zip(xs[1:], vals):
                d.text((x, y), t, font=fs["mid"], fill=INK)
            y += 56
        y += 26
    for j, t in enumerate(("“E 差多少倍”：辨识出的 E 和真值相差的倍数（不分偏大偏小），取 5 个物体的中位数；1.00 倍就是完全一致",
                           "每种设置每个物体只跑了 1 次；5 个物体的中位数会被个别物体带着走，逐个物体的结果见各段画面下面的数")):
        d.text((124, y + 10 + j * 40), t, font=fs["body"], fill=MUTED)
    return np.array(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["sim", "stills", "video"], required=True)
    ap.add_argument("--inputs", required=True); ap.add_argument("--init_root", default="")
    ap.add_argument("--fem_runs", required=True); ap.add_argument("--mpm_sil", required=True); ap.add_argument("--mpm_flow", required=True)
    ap.add_argument("--mono_root", default=None, help="数据集根目录（用里面的 neohookean/<物体>/images/）")
    ap.add_argument("--frames_dir", default=None, help="或者：只含 <物体>/<相机>_<帧>.png 的目录")
    ap.add_argument("--objs", nargs="+", default=list(OBJS))
    ap.add_argument("--work", required=True); ap.add_argument("--out", default="mpm_comparison.mp4")
    a = ap.parse_args()
    ex = os.path.expanduser
    work = ex(a.work); os.makedirs(work, exist_ok=True)
    if a.stage == "sim":
        return stage_sim(a, work)
    frame_path = (lambda o, ci, k: os.path.join(ex(a.mono_root), "neohookean", o, "images", f"{ci:03d}_{k:03d}.png")) if a.mono_root else (lambda o, ci, k: os.path.join(ex(a.frames_dir), o, f"{ci:03d}_{k:03d}.png"))
    mask_path = lambda o, ci, k: os.path.join(ex(a.inputs), f"neohookean__{o}", "masks", f"{ci:03d}_{k:03d}.png")
    fs = fonts()
    allm = {s: {o: {key: json.load(open(os.path.join(run_dir(a, key, o, s), "metrics.json"))) for key, _, _, _ in METHODS} for o in OBJS} for s, _, _ in SETTINGS}
    load_sims = lambda o, s: {key: np.load(os.path.join(work, "sim", f"{o}__{s}__{key}.npz"))["S"] for key, _, _, _ in METHODS}
    if a.stage == "stills":
        sd = os.path.join(work, "stills"); os.makedirs(sd, exist_ok=True)
        for si, obj, k in ((0, a.objs[0], 12), (1, a.objs[-1], 20)):
            fr = object_frames(si, obj, OBJS.index(obj), len(OBJS), load_sims(obj, SETTINGS[si][0]), allm[SETTINGS[si][0]][obj], frame_path, mask_path, MC.load_cams(ex(a.inputs), obj), fs, only=[k])
            Image.fromarray(fr[k]).save(os.path.join(sd, f"still_{si}_{obj}_{k:02d}.png"))
        for name, card in (("title", title_card(fs)), ("part0", part_card(0, fs)), ("summary", summary_card(allm, fs))):
            Image.fromarray(card).save(os.path.join(sd, f"card_{name}.png"))
        print("stills ->", sd); return
    sc = os.path.join(work, "scenes"); os.makedirs(sc, exist_ok=True)
    scenes = [os.path.join(sc, "scene_00_title.mp4")]
    MC.write_scene(scenes[0], [title_card(fs)] * (5 * FPS_IN))
    for si, (setting, _, _) in enumerate(SETTINGS):
        scenes.append(os.path.join(sc, f"scene_{si + 1}0_part.mp4")); MC.write_scene(scenes[-1], [part_card(si, fs)] * (3 * FPS_IN))
        for i, obj in enumerate(OBJS):
            fr = object_frames(si, obj, i, len(OBJS), load_sims(obj, setting), allm[setting][obj], frame_path, mask_path, MC.load_cams(ex(a.inputs), obj), fs)
            T = len(fr)
            order = [0] * 6 + list(range(T)) + [T - 1] * 6 + list(range(T)) + [T - 1] * 6 if si == 0 else [0] * 6 + list(range(T)) + [T - 1] * 9      # 第一部分每个物体放两遍，第二部分放一遍
            scenes.append(os.path.join(sc, f"scene_{si + 1}{i + 1}_{obj}.mp4")); MC.write_scene(scenes[-1], (fr[k] for k in order))
            print("scene", setting, obj, flush=True)
    scenes.append(os.path.join(sc, "scene_99_summary.mp4")); MC.write_scene(scenes[-1], [summary_card(allm, fs)] * (9 * FPS_IN))
    MC.concat(scenes, ex(a.out)); print("saved", a.out)


if __name__ == "__main__":
    main()
