#!/usr/bin/env python3
"""画“几何 + 物理联合辨识”的三张图，并把各设置的汇总表写成 CSV。

用法：
  python make_fem_figures.py --metrics ../results/fem/fem_pipeline_metrics.csv \
                             --history ../results/fem/fem_pipeline_history.csv --out ../results/fem
  # 图 8（轮廓对比）还需要每次运行的 frames/ 和数据集掩码（不在公开仓库里，见 README）：
  python make_fem_figures.py ... --runs ~/vx/out/fem_pipeline --inputs ~/vx/out/fem_inputs

输出：fem_fig6_joint_pipeline.png、fem_fig7_histories.png、（fem_fig8_silhouettes.png）、
      fem_summary_by_setting.csv、fem_table_by_object.csv、fem_readme_tables.md、fem_readme_forward.md（README 里的表）
"""
import argparse, json, os, sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

BLUE, ORANGE, GREY = "#1F5FA8", "#B85C12", "#C9C9C9"
SET = ["sam3d_none", "sam3d_scale", "sam3d_ffd", "gt_none"]
XLAB = {"sam3d_none": "几何不调", "sam3d_scale": "+ 尺度", "sam3d_ffd": "+ 尺度\n+ FFD", "gt_none": "真值几何"}
SUMMARY_COLS = ["absE", "absnu", "v0_err", "scale_err", "cd_shape", "cd_raw", "cd_traj_train", "cd_traj_future", "iou_ref_train", "iou_novel_train", "iou_novel_future"]


def style():
    """图的通用设置：三档字号（9 / 8 / 7 pt）、只留左和下两条轴线、图例不加框、400 dpi。"""
    have = {f.name for f in font_manager.fontManager.ttflist}
    cjk = [n for n in ("Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "Microsoft YaHei", "SimHei", "WenQuanYi Zen Hei") if n in have]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": cjk + ["DejaVu Sans"], "axes.unicode_minus": False,
                         "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "regular",
                         "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "axes.grid": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def load_tables(metrics, history):
    pm = pd.read_csv(metrics)
    pm["obj"] = pm["object"].str.replace("neohookean__", "")
    pm["stopped"] = pm["stopped_early"].fillna(False).astype(bool)
    pm["absE"] = pm.log10E_err.abs()                 # E 差多少个数量级
    pm["absnu"] = pm.nu_err.abs()
    pm["scale_err"] = 100 * (pm.s_align - 1).abs()   # 拟合后的静止形状还差多少尺度才对得上真值（%）
    ph = pd.read_csv(history)
    ph["obj"] = ph["object"].str.replace("neohookean__", "")
    s0 = pm[pm.setting == "sam3d_none"].groupby("obj").s_align.first()    # SAM 3D 初始几何需要乘的尺度
    ph["s_ratio"] = ph.s / ph.obj.map(s0)
    ph["E_ratio"] = ph.E / ph.obj.map(pm.groupby("obj").E_true.first())
    return pm, ph


def summary_tables(pm):
    g = pm.groupby(["video", "setting"])
    med = g[SUMMARY_COLS].median().add_suffix("_median")
    mx = g[["absE", "scale_err", "cd_traj_train"]].max().add_suffix("_max")
    out = pd.concat([g.size().rename("n_runs"), g.stopped.sum().rename("n_stopped_early"), med, mx], axis=1).reset_index()
    out["setting"] = pd.Categorical(out.setting, SET, ordered=True)
    out = out.sort_values(["video", "setting"], ascending=[False, True]).reset_index(drop=True)
    by_obj = pm[["obj", "video", "setting", "stopped", "n_iters_done", "E_true", "E_fit", "log10E_err", "nu_true", "nu_fit", "v0_err", "s_fit", "s_align", "scale_err",
                 "cd_shape", "cd_raw", "cd_traj_train", "cd_traj_future", "iou_ref_train", "iou_novel_train", "iou_novel_future", "seconds"]].copy()
    by_obj["setting"] = pd.Categorical(by_obj.setting, SET, ordered=True)
    by_obj = by_obj.sort_values(["video", "obj", "setting"], ascending=[False, True, True]).reset_index(drop=True)
    return out, by_obj


SET_ZH = {"sam3d_none": "SAM 3D 几何不调", "sam3d_scale": "SAM 3D + 尺度", "sam3d_ffd": "SAM 3D + 尺度 + FFD", "gt_none": "真值几何"}
VIDEO_ZH = {"twin": "孪生视频（FEM 仿的，没有模型差异）", "dataset": "数据集视频（MPM 仿的）"}


def markdown_tables(pm, forward_csv=None):
    """README 里用的几张表（Markdown）。返回 {名字: 文本}。"""
    out = {}
    lines = []
    for video in ("twin", "dataset"):
        d = pm[pm.video == video]
        lines += [f"**{VIDEO_ZH[video]}**，5 个物体的中位数：", "",
                  "| 设置 | E 误差（数量级） | ν 误差 | 尺度误差 % | 形状误差 % | 绝对误差 % | 轨迹误差 %（训练帧 / 之后） | 留出视角 IoU（训练帧 / 之后） | 没跑满的运行 |", "|---|---|---|---|---|---|---|---|---|"]
        for st in SET:
            g = d[d.setting == st]
            if not len(g):
                continue
            m = g[SUMMARY_COLS].median()
            lines.append(f"| {SET_ZH[st]} | {m.absE:.2f} | {m.absnu:.2f} | {m.scale_err:.1f} | {m.cd_shape:.2f} | {m.cd_raw:.1f} | {m.cd_traj_train:.1f} / {m.cd_traj_future:.1f} | "
                         f"{m.iou_novel_train:.2f} / {m.iou_novel_future:.2f} | {int(g.stopped.sum())} / {len(g)} |")
        lines.append("")
    lines += ["- E 误差：|log10(拟合值 / 真值)|，0.3 约等于差 2 倍，1 等于差 10 倍。", "- 尺度误差：拟合后的静止形状还要再乘多少尺度才对得上真值，离 1 差多少。",
              "- 形状误差、绝对误差：表面 Chamfer 距离（对齐尺度之后 / 不对齐），单位是真值包围盒对角线的百分比。", "- 轨迹误差：每一帧拟合表面和真值表面的 Chamfer 距离，对帧取平均。",
              "- 留出视角 IoU：没参与训练的 11 个相机里，轮廓的交并比。", ""]
    for video in ("twin", "dataset"):
        d = pm[pm.video == video].set_index(["obj", "setting"])
        lines += [f"**{VIDEO_ZH[video]}**，每个物体，“SAM 3D + 尺度 + FFD”这一种设置（括号里是真值几何、只辨识物理的结果）：", "",
                  "| 物体 | SAM 3D 需要的尺度 | 拟合后还差的尺度 % | E 真值 | E 拟合 | E 的 log10 差 | ν 真值 | ν 拟合 | 留出视角 IoU：几何不调 → 一起调 |", "|---|---|---|---|---|---|---|---|---|"]
        for obj in sorted(pm.obj.unique()):
            if (obj, "sam3d_ffd") not in d.index:
                continue
            f, g, n = d.loc[(obj, "sam3d_ffd")], d.loc[(obj, "gt_none")], d.loc[(obj, "sam3d_none")]
            lines.append(f"| {obj}{' †' if f.stopped else ''} | {n.s_align:.3f} | {f.scale_err:.1f} | {f.E_true:.3g} | {f.E_fit:.3g}（{g.E_fit:.3g}） | {f.log10E_err:+.2f}（{g.log10E_err:+.2f}） | "
                         f"{f.nu_true:.3f} | {f.nu_fit:.3f}（{g.nu_fit:.3f}） | {n.iou_novel_train:.2f}{'*' if n.stopped else ''} → {f.iou_novel_train:.2f} |")
        lines.append("")
    lines += ["† 这次运行到时间上限停下，没跑满 250 次迭代。 \\* “几何不调”那次运行中途停掉，是按日志里最后一组参数评测的。", ""]
    out["TABLES"] = "\n".join(lines)
    if forward_csv and os.path.exists(forward_csv):
        fc = pd.read_csv(forward_csv); fc["obj"] = fc.object.str.replace("neohookean__", "")
        fl = ["   | 物体 | 触地的帧 | 触地前 | 训练帧（前 16 帧） | 之后 8 帧 |", "   |---|---|---|---|---|"]
        for obj, d in fc.groupby("obj"):
            fl.append(f"   | {obj} | {int(d[d.after_contact == 1].frame.min())} | {d[d.after_contact == 0].point_err_pct.mean():.2f} | {d[d.phase == 'train'].point_err_pct.mean():.2f} | {d[d.phase == 'future'].point_err_pct.mean():.2f} |")
        fl += ["", "   数字是逐点误差的平均，单位是真值包围盒对角线的百分比。"]
        out["FORWARD"] = "\n".join(fl)
    return out


def _letter(ax, s, dx=-0.17, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")


def fig6(pm, path):
    """四个面板的汇总：E 的误差、尺度误差、训练帧内的轨迹误差、留出视角 IoU；横轴是“物理之外还调了什么”。"""
    OBJ = sorted(pm.obj.unique())

    def strip(ax, metric, settings):
        for video, col, mk, off in (("twin", BLUE, "o", -0.17), ("dataset", ORANGE, "s", 0.17)):
            for si, st in enumerate(settings):
                d = pm[(pm.video == video) & (pm.setting == st)]
                for _, r in d.iterrows():
                    x = si + off + 0.05 * (OBJ.index(r.obj) - 2)
                    if r.stopped:
                        ax.plot(x, r[metric], "x", ms=5, mew=1.3, color=col, zorder=3)
                    else:
                        ax.plot(x, r[metric], mk, ms=4.6, mfc=("white" if video == "twin" else col), mec=col, mew=1.2, zorder=3)
                if len(d):
                    ax.plot([si + off - 0.15, si + off + 0.15], [d[metric].median()] * 2, color=col, lw=2.2, zorder=2, solid_capstyle="butt")
        ax.set_xticks(range(len(settings))); ax.set_xticklabels([XLAB[s] for s in settings]); ax.set_xlim(-0.55, len(settings) - 0.45)

    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(7.05, 5.9), constrained_layout=True)
    strip(a, "absE", SET); a.set_ylabel("E 的误差（数量级，|log10 比值|）"); a.set_ylim(-0.04, 1.42)
    a.set_title("真值几何下 E 的中位误差最小")
    strip(b, "scale_err", SET[:3]); b.set_ylabel("尺度误差（%）"); b.set_ylim(-2, 56)
    b.set_title("调尺度后中位尺度误差降到 8% 以下")
    strip(c, "cd_traj_train", SET); c.set_yscale("log"); c.set_ylim(0.5, 120)
    c.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100])); c.yaxis.set_major_formatter(FixedFormatter(["1", "2", "5", "10", "20", "50", "100"])); c.yaxis.set_minor_locator(NullLocator())
    c.set_ylabel("轨迹误差（% 对角线，对数轴）"); c.set_title("训练帧内的轨迹误差")
    strip(d, "iou_novel_train", SET); d.set_ylabel("留出视角轮廓 IoU"); d.set_ylim(-0.03, 1.03); d.set_title("留出视角的轮廓 IoU（训练帧）")
    h = [Line2D([], [], marker="o", ls="none", mfc="white", mec=BLUE, mew=1.2, ms=4.6, label="孪生视频（FEM 仿的）"),
         Line2D([], [], marker="s", ls="none", mfc=ORANGE, mec=ORANGE, ms=4.6, label="数据集视频（MPM 仿的）"),
         Line2D([], [], marker="x", ls="none", color="#555555", mew=1.3, ms=5, label="中途停掉（E 一路变大或超时）"),
         Line2D([], [], color="#555555", lw=2.2, label="中位数（每组 5 个物体）")]
    b.legend(handles=h, loc="upper right", fontsize=8, handlelength=1.6, borderaxespad=0.2)
    a.text(0.03, 0.97, "↓ 越低越好", transform=a.transAxes, ha="left", va="top", fontsize=8, color="#6B6B6B")
    d.text(0.03, 0.97, "↑ 越高越好", transform=d.transAxes, ha="left", va="top", fontsize=8, color="#6B6B6B")
    for ax, L in zip((a, b, c, d), "abcd"):
        _letter(ax, L)
    fig.savefig(path)
    return fig


def fig7(pm, ph, path):
    """尺度和 E 随迭代的变化，每列一个物体。"""
    OBJ = sorted(pm.obj.unique())
    fig, axs = plt.subplots(2, 5, figsize=(7.2, 3.9), sharex=True, gridspec_kw=dict(wspace=0.10, hspace=0.14, left=0.085, right=0.995, top=0.90, bottom=0.21))
    for j, obj in enumerate(OBJ):
        a, b = axs[0, j], axs[1, j]
        for video, col in (("twin", BLUE), ("dataset", ORANGE)):
            d = ph[(ph.obj == obj) & (ph.video == video)]
            f = d[d.setting == "sam3d_ffd"].sort_values("it"); g = d[d.setting == "gt_none"].sort_values("it")
            a.plot(f.it, f.s_ratio, color=col, lw=1.3)
            b.plot(f.it, f.E_ratio, color=col, lw=1.3); b.plot(g.it, g.E_ratio, color=col, lw=1.0, ls=(0, (4, 2)))
            if len(f) and f.it.max() < 250:      # 没跑满 250 次的运行，在最后一个点上打叉
                a.plot(f.it.iloc[-1], f.s_ratio.iloc[-1], "x", color=col, ms=5, mew=1.3); b.plot(f.it.iloc[-1], f.E_ratio.iloc[-1], "x", color=col, ms=5, mew=1.3)
        a.axhline(1, color="#6B6B6B", lw=0.7, zorder=0); b.axhline(1, color="#6B6B6B", lw=0.7, zorder=0)
        a.set_ylim(0.55, 1.6); b.set_yscale("log"); b.set_ylim(0.012, 30); a.set_xlim(0, 255); a.set_xticks([0, 100, 200])
        b.yaxis.set_major_locator(FixedLocator([0.1, 1, 10])); b.yaxis.set_major_formatter(FixedFormatter(["0.1", "1", "10"])); b.yaxis.set_minor_locator(NullLocator())
        a.set_title(obj.split("_")[0].capitalize(), loc="center")
        if j:
            a.tick_params(labelleft=False); b.tick_params(labelleft=False)
    axs[0, 0].set_ylabel("尺度 ÷ 需要的尺度"); axs[1, 0].set_ylabel("E ÷ 真值（对数轴）")
    fig.text(0.54, 0.115, "迭代次数", ha="center", va="center", fontsize=9)
    h = [Line2D([], [], color=BLUE, lw=1.3, label="孪生视频（FEM 仿的）"), Line2D([], [], color=ORANGE, lw=1.3, label="数据集视频（MPM 仿的）"),
         Line2D([], [], color="#555555", lw=1.3, label="SAM 3D 几何，尺度 + FFD + 物理一起调"), Line2D([], [], color="#555555", lw=1.0, ls=(0, (4, 2)), label="真值几何，只调物理"),
         Line2D([], [], color="#555555", marker="x", ls="none", ms=5, mew=1.3, label="到时间上限停下"), Line2D([], [], color="#6B6B6B", lw=0.7, label="正确值")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=7, handlelength=2.0, columnspacing=1.4, bbox_to_anchor=(0.54, -0.012))
    fig.savefig(path)
    return fig


def fig8(pm, runs, inputs, path, objs=("CHICKEN_NESTING", "WHALE_WHISTLE_6PCS_SET", "BIRD_RATTLE"), frames=(0, 10, 15, 23), cams=(0, 6), video="dataset", n_train=16):
    """观测轮廓（灰）和拟合模型的轮廓（虚线：几何不调；实线：几何 + 物理一起调），训练相机和一个留出相机。"""
    from PIL import Image
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here); sys.path.insert(0, os.path.dirname(here))
    import fem_ffd as FE
    import ffd_geometry_correction as FG

    def est_masks(obj, setting, ci):
        cam = json.load(open(os.path.join(inputs, f"neohookean__{obj}", "camera.json")))
        K = np.array(cam["cameras"][ci]["intrinsics"], float); w2c = np.linalg.inv(np.array(cam["cameras"][ci]["c2w"], float)[0])
        return [FE.render_mask(FE.project_np(FG.read_ply_xyz(os.path.join(runs, f"neohookean__{obj}__{video}__{setting}", "frames", f"est_{k:03d}.ply")), K, w2c), (cam["height"], cam["width"])) for k in frames]

    def obs_masks(obj, ci):
        out = []
        for k in frames:
            m = np.array(Image.open(os.path.join(inputs, f"neohookean__{obj}", "masks", f"{ci:03d}_{k:03d}.png")))
            out.append((m[..., 0] if m.ndim == 3 else m) > 127)
        return out

    nf = len(frames)
    fig, axs = plt.subplots(len(objs), 2 * nf, figsize=(7.2, 3.35), gridspec_kw=dict(wspace=0.04, hspace=0.10, left=0.085, right=0.995, top=0.86, bottom=0.10))
    for r, obj in enumerate(objs):
        for c0, ci in enumerate(cams):
            ob, m_no, m_ffd = obs_masks(obj, ci), est_masks(obj, "sam3d_none", ci), est_masks(obj, "sam3d_ffd", ci)
            ys, xs = np.where(np.any(ob + m_no + m_ffd, 0)); cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
            half = max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 + 12       # 同一物体同一相机的各帧用同一个正方形窗口
            for j, k in enumerate(frames):
                ax = axs[r, nf * c0 + j]
                ax.imshow(np.where(ob[j], 0.79, 1.0), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                ax.contour(m_no[j].astype(float), levels=[0.5], colors=[BLUE], linewidths=0.9, linestyles="--")
                ax.contour(m_ffd[j].astype(float), levels=[0.5], colors=[ORANGE], linewidths=1.1)
                ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy + half, cy - half); ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color("#9A9A9A")
                if r == 0:
                    ax.set_title(f"第 {k} 帧" + ("*" if k >= n_train else ""), fontsize=7, loc="center", pad=2)
        axs[r, 0].set_ylabel(obj.split("_")[0].capitalize(), fontsize=8)
    fig.text(0.085 + 0.455 * 0.5, 0.955, "训练用的相机", ha="center", va="center", fontsize=9)
    fig.text(0.085 + 0.455 * 1.5, 0.955, "留出的相机（没参与训练）", ha="center", va="center", fontsize=9)
    h = [Patch(fc=GREY, ec="none", label="观测到的轮廓"), Line2D([], [], color=BLUE, ls="--", lw=0.9, label="只辨识物理（几何不调）"),
         Line2D([], [], color=ORANGE, lw=1.1, label="几何 + 物理一起调（尺度 + FFD）"), Line2D([], [], ls="none", label="* 这一帧没参与训练")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=7, handlelength=1.6, columnspacing=1.4, bbox_to_anchor=(0.54, -0.005))
    fig.savefig(path)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--history", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default=None, help="run_fem_pipeline.py 的输出目录（画图 8 用）")
    ap.add_argument("--inputs", default=None, help="make_fem_inputs.py 的输出目录（画图 8 用）")
    a = ap.parse_args()
    out = os.path.expanduser(a.out); os.makedirs(out, exist_ok=True)
    style()
    pm, ph = load_tables(os.path.expanduser(a.metrics), os.path.expanduser(a.history))
    summ, by_obj = summary_tables(pm)
    summ.round(4).to_csv(os.path.join(out, "fem_summary_by_setting.csv"), index=False)
    by_obj.round(4).to_csv(os.path.join(out, "fem_table_by_object.csv"), index=False)
    for name, text in markdown_tables(pm, os.path.join(out, "fem_forward_check.csv")).items():
        open(os.path.join(out, f"fem_readme_{name.lower()}.md"), "w").write(text + "\n")
    print(summ[["video", "setting", "n_runs", "n_stopped_early", "absE_median", "scale_err_median", "cd_traj_train_median", "iou_novel_train_median"]].round(3).to_string(index=False))
    plt.close(fig6(pm, os.path.join(out, "fem_fig6_joint_pipeline.png")))
    plt.close(fig7(pm, ph, os.path.join(out, "fem_fig7_histories.png")))
    if a.runs and a.inputs:
        plt.close(fig8(pm, os.path.expanduser(a.runs), os.path.expanduser(a.inputs), os.path.join(out, "fem_fig8_silhouettes.png")))
    print("saved to", out)


if __name__ == "__main__":
    main()
