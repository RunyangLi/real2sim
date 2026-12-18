#!/usr/bin/env python3
"""重画“真实 SAM 3D 误差 + FFD 校正”的两张图（results/sam3d/ 里的 fig4、fig5）。

  python make_sam3d_figures.py                       # 默认读 results/sam3d/，图写到 results/sam3d/
  python make_sam3d_figures.py --gt_root <目录>      # fig5 需要真值表面 gt_surface_world.ply

fig4 只需要 ffd_sam3d_metrics_all.csv。
fig5 还需要每个物体的点云；真值表面（gt_surface_world.ply）来自数据集，没有放进仓库：
    用 run_ffd_on_sam3d.py 重新评测会写出来，或者从本地数据包 results/ffd_sam3d/<物体>/ 里拿，
    然后用 --gt_root 指向那个目录。找不到真值时只画 fig4。
依赖：numpy, pandas, scipy, matplotlib。
"""
import argparse, json, os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["init", "tan1", "v1", "v3", "v5", "vall", "gt3d"]
BLUE, ORANGE, GREEN, GREY = "#1F5FA8", "#B85C12", "#1B7F5C", "#A8A8A8"
XS, XG = [0, 1, 2, 3, 4, 5], 6.4
XL = ["SAM 3D\n初始", "1 视角\n仅切向", "1 视角", "3 视角", "5 视角", "全部\n视角", "3D 真值\n监督"]
VC = ["init", "tan1", "v1", "v3", "v5", "vall"]


def style():
    names = {f.name for f in font_manager.fontManager.ttflist}
    cjk = [n for n in ("Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "Heiti SC", "Microsoft YaHei", "SimHei", "WenQuanYi Micro Hei") if n in names]
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": cjk + ["DejaVu Sans"], "axes.unicode_minus": False,
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.titleweight": "regular", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def tab(d, init, metric):
    return d[d.init == init].pivot_table(index="obj", columns="stage", values=metric).reindex(columns=ORDER)


def draw_objects(ax, t):
    for _, r in t.iterrows():
        ax.plot(XS, r[VC].values, color=GREY, lw=0.7, alpha=0.75, zorder=1)
        if np.isfinite(r.get("gt3d", np.nan)):
            ax.plot([XG], [r["gt3d"]], "o", ms=2.6, color=GREY, alpha=0.75, zorder=1)


def draw_median(ax, t, color, marker="o", ls="-"):
    m = t.median()
    ax.plot(XS, m[VC].values, color=color, lw=2.0, ls=ls, marker=marker, ms=5, zorder=3)
    if np.isfinite(m.get("gt3d", np.nan)):
        ax.plot([XG], [m["gt3d"]], marker=marker, ms=5, color=color, ls="none", zorder=3)
    return m


def xaxis(ax):
    ax.set_xticks(XS + [XG]); ax.set_xticklabels(XL); ax.set_xlim(-1.0, XG + 0.75)
    ax.axvline(5.7, color="#C8C8C8", lw=0.6, ls=":", zorder=0)


def letter(ax, s):
    ax.text(-0.17, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def fig4(df, out):
    mono, vid = df[df.dataset == "monophysics"], df[df.dataset == "vid2sim"]
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(7.05, 5.8), constrained_layout=True)
    ta = tab(mono, "sam3d", "cd_shape"); draw_objects(a, ta); ma = draw_median(a, ta, BLUE)
    a.set_title(f"≥3 个视角时 {len(ta)} 个物体的形状误差全部下降" if (ta[["v3", "v5", "vall"]].lt(ta["init"], axis=0)).all().all() else "形状误差随视角数的变化")
    a.set_ylabel("形状误差（% 包围盒对角线）"); xaxis(a); a.set_ylim(0, 7.2)
    a.annotate(f"{ma['init']:.1f}", (0, ma["init"]), xytext=(-7, 0), textcoords="offset points", color=BLUE, ha="right", va="center", fontsize=8)
    a.annotate(f"{ma['vall']:.1f}", (5, ma["vall"]), xytext=(6, 5), textcoords="offset points", color=BLUE, ha="left", va="center", fontsize=8)
    a.annotate(f"{ma['gt3d']:.1f}", (XG, ma["gt3d"]), xytext=(7, 0), textcoords="offset points", color=BLUE, ha="left", va="center", fontsize=8)
    worst = ta["init"].idxmax()
    a.text(2.0, ta.loc[worst, "v1"] + 0.35, worst, color="#6B6B6B", fontsize=7, ha="center", va="bottom")
    a.text(4.05, 4.25, "单个物体", color="#6B6B6B", fontsize=8, ha="left", va="center")
    a.text(1.0, ma["tan1"] - 0.65, f"中位数 (n = {len(ta)})", color=BLUE, fontsize=8, ha="center", va="top")
    a.text(0.99, 0.985, "↓ 越低越好", transform=a.transAxes, ha="right", va="top", fontsize=8, color="#6B6B6B")

    tb = tab(mono, "sam3d", "cd_raw"); draw_objects(b, tb); mb = draw_median(b, tb, BLUE)
    b.set_yscale("log"); b.set_ylim(0.7, 130)
    b.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100])); b.yaxis.set_major_formatter(FixedFormatter(["1", "2", "5", "10", "20", "50", "100"]))
    b.yaxis.set_minor_locator(NullLocator())
    b.set_title("绝对误差主要是尺度误差，多视角后消除"); b.set_ylabel("绝对误差（% 对角线，对数轴）"); xaxis(b)
    b.annotate(f"{mb['init']:.0f}", (0, mb["init"]), xytext=(-7, 0), textcoords="offset points", color=BLUE, ha="right", va="center", fontsize=8)
    b.annotate(f"{mb['vall']:.1f}", (5, mb["vall"]), xytext=(6, 6), textcoords="offset points", color=BLUE, ha="left", va="center", fontsize=8)

    draw_median(c, ta, BLUE); draw_median(c, tab(mono, "sam3d_raw", "cd_shape"), ORANGE, marker="s", ls="--")
    c.set_title("两种初始位姿，多视角后结果接近"); c.set_ylabel("形状误差中位数（% 对角线）"); xaxis(c); c.set_ylim(0, 6.2)
    c.text(0.3, 5.25, "SAM 3D 原始位姿", color=ORANGE, fontsize=8, ha="left", va="bottom")
    c.text(-0.3, 2.45, "经 MonoPhysics\n位姿对齐", color=BLUE, fontsize=8, ha="left", va="top")

    XD, VD = [0, 1, 2, 3, 4], ["init", "v1", "v3", "v5", "vall"]
    tm, tv = tab(mono, "sam3d", "iou_hold_mask"), tab(vid, "sam3d", "iou_hold_mask")
    for t, col in ((tm, BLUE), (tv, GREEN)):
        for _, r in t.iterrows():
            d.plot(XD, r[VD].values, color=col, lw=0.6, alpha=0.28, zorder=1)
    h1, = d.plot(XD, tm.median()[VD].values, color=BLUE, lw=2.0, marker="o", ms=5, zorder=3, label=f"MonoPhysics (n = {len(tm)})")
    h2, = d.plot(XD, tv.median()[VD].values, color=GREEN, lw=2.0, ls="--", marker="^", ms=5.5, zorder=3, label=f"Vid2Sim (n = {len(tv)})")
    d.set_xticks(XD); d.set_xticklabels(["SAM 3D\n初始", "1 视角", "3 视角", "5 视角", "全部\n视角"]); d.set_xlim(-0.4, 4.5); d.set_ylim(-0.04, 1.02)
    d.set_ylabel("留出视角轮廓 IoU")
    d.set_title(f"留出视角 IoU 中位数：3 个视角即到 {min(tm.median()['v3'], tv.median()['v3']):.2f}")
    d.legend(handles=[h1, h2], loc="center right", bbox_to_anchor=(1.0, 0.42), handlelength=2.6)
    d.text(0.99, 0.02, "↑ 越高越好", transform=d.transAxes, ha="right", va="bottom", fontsize=8, color="#6B6B6B")
    for ax, s in zip((a, b, c, d), "abcd"):
        letter(ax, s)
    fig.savefig(out); plt.close(fig); print("写出", out)


def read_ply(path):
    raw = open(path, "rb").read()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    n = int([l for l in raw[:end].decode("ascii", "replace").splitlines() if l.startswith("element vertex")][0].split()[-1])
    return np.frombuffer(raw[end:end + 12 * n], "<f4").reshape(n, 3).astype(float)   # 本仓库写出的 PLY 只有 x y z（float32）


def surface_idx(P, k=24, thr=0.22):
    d, nn = cKDTree(P).query(P, k=k + 1)
    return np.nonzero(np.linalg.norm(P - P[nn[:, 1:]].mean(1), axis=1) / d[:, -1] > thr)[0]


def fig5(df, obj_root, gt_root, out):
    mono = df[df.dataset == "monophysics"]
    t_init = tab(mono, "sam3d", "cd_shape")["init"].sort_values()
    pick = [t_init.index[-1], t_init.index[len(t_init) // 2], t_init.index[0]]          # 初始形状误差：最差 / 中位 / 最好
    full = {o.split("/")[-1]: o.replace("/", "__") for o in mono.object.unique()}
    if not all(os.path.exists(os.path.join(gt_root, full[o], "gt_surface_world.ply")) for o in pick):
        print("找不到 gt_surface_world.ply（见文件头说明），跳过 fig5"); return
    cmap = LinearSegmentedColormap.from_list("err", matplotlib.colormaps["magma_r"](np.linspace(0.12, 1.0, 256))); norm = Normalize(0, 8.0)
    cols = [("init_aligned", "init", "SAM 3D 初始"), ("ffd_aligned_3views", "v3", "FFD，3 个视角"), ("ffd_aligned_{N}views", "vall", "FFD，全部视角"), ("ffd_aligned_gt3d", "gt3d", "FFD，3D 真值监督")]
    fig, axs = plt.subplots(3, 4, figsize=(7.1, 5.6), constrained_layout=True)
    for i, ob in enumerate(pick):
        dd = os.path.join(obj_root, full[ob])
        P = json.load(open(os.path.join(dd, "ffd_params_aligned.json")))
        c2w = np.array(P["_meta"]["ref_c2w"], float); R, tc = c2w[:3, :3], c2w[:3, 3]; nfit = len(P["_meta"]["fit_cams"])
        gt = read_ply(os.path.join(gt_root, full[ob], "gt_surface_world.ply")); tree = cKDTree(gt)
        diag = float(mono[mono.obj == ob].gt_diag.iloc[0])
        side = lambda X: np.stack([((X - tc) @ R)[:, 2], -((X - tc) @ R)[:, 1]], 1)       # 横轴=参考相机视线方向，纵轴=相机的上方
        G = side(gt); clouds = []
        for stem, stage, _ in cols:
            E = read_ply(os.path.join(dd, stem.replace("{N}", str(nfit)) + "_world.ply")); E = E[surface_idx(E)]
            clouds.append((side(E), 100 * tree.query(E)[0] / diag, stage))
        allp = np.vstack([G] + [c[0] for c in clouds]); lo, hi = allp.min(0), allp.max(0); pad = 0.04 * (hi - lo).max()
        for j, (S, dist, stage) in enumerate(clouds):
            ax = axs[i, j]; ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_visible(False)
            ax.scatter(G[:, 0], G[:, 1], s=0.5, c="#BDBDBD", linewidths=0, rasterized=True, zorder=1)
            o = np.argsort(dist)
            ax.scatter(S[o, 0], S[o, 1], s=0.5, c=dist[o], cmap=cmap, norm=norm, linewidths=0, rasterized=True, zorder=2)
            ax.set_xlim(lo[0] - pad, hi[0] + pad); ax.set_ylim(lo[1] - pad, hi[1] + pad); ax.set_aspect("equal", adjustable="box")
            v = mono[(mono.obj == ob) & (mono.init == "sam3d") & (mono.stage == stage)].iloc[0].cd_raw
            ax.text(0.5, -0.02, f"绝对误差 {v:.0f}%" if v >= 9.95 else f"绝对误差 {v:.1f}%", transform=ax.transAxes, ha="center", va="top", fontsize=8, color="#3A3A3A")
            if i == 0: ax.set_title(cols[j][2], loc="center")
        axs[i, 0].text(-0.06, 0.5, ob, transform=axs[i, 0].transAxes, rotation=90, ha="right", va="center", fontsize=8)
    axs[0, 0].annotate("相机视线", xy=(0.62, 1.0), xytext=(0.05, 1.0), xycoords="axes fraction", textcoords="axes fraction", fontsize=7, color="#6B6B6B", va="center", ha="left",
                       arrowprops=dict(arrowstyle="->", color="#6B6B6B", lw=0.8))
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axs, location="right", shrink=0.55, aspect=22, pad=0.015)
    cb.set_ticks([0, 2, 4, 6, 8]); cb.set_ticklabels(["0", "2", "4", "6", "≥8"]); cb.set_label("到真值表面的距离（% 包围盒对角线）")
    fig.savefig(out, dpi=220); plt.close(fig); print("写出", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(HERE, "results", "sam3d"))
    ap.add_argument("--gt_root", default=None, help="含 <物体>/gt_surface_world.ply 的目录；默认和 --results/objects 相同")
    ap.add_argument("--out_dir", default=None)
    a = ap.parse_args()
    out_dir = a.out_dir or a.results; os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(os.path.join(a.results, "ffd_sam3d_metrics_all.csv")); df["obj"] = df["object"].str.split("/").str[-1]
    if "stage" not in df.columns:      # run_ffd_on_sam3d.py 直接写出的 metrics 没有 stage 这一列，这里补上
        def stage(r):
            if r["condition"] == "init": return "init"
            if r["condition"] == "ffd_gt3d": return "gt3d"
            if r["condition"] == "ffd_silhouette_tangential": return "tan1"
            return {1: "v1", 3: "v3", 5: "v5"}.get(int(r["n_views"]), "vall")
        df["stage"] = df.apply(stage, axis=1)
    style()
    fig4(df, os.path.join(out_dir, "ffd_fig4_sam3d_real.png"))
    obj_root = os.path.join(a.results, "objects")
    fig5(df, obj_root, a.gt_root or obj_root, os.path.join(out_dir, "ffd_fig5_sam3d_examples.png"))


if __name__ == "__main__":
    main()
