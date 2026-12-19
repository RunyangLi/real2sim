#!/usr/bin/env python3
"""MPM 版和光流版的结果：把四组运行并成一张表，出汇总表和一张对比图。

  FEM / 轮廓          之前的结果（results/fem/fem_pipeline_metrics.csv）
  FEM / 轮廓 + 光流    fem_flow
  MPM / 轮廓          mpm_sil
  MPM / 轮廓 + 光流    mpm_flow

用法：
  python collect_results.py --runs <云电脑输出>/mpm_sil  --out ../results/mpm --prefix mpm_sil
  python collect_results.py --runs <云电脑输出>/mpm_flow --out ../results/mpm --prefix mpm_flow
  python collect_results.py --runs <云电脑输出>/fem_flow --out ../results/mpm --prefix fem_flow
  python make_mpm_figures.py --fem ../results/fem/fem_pipeline_metrics.csv --dir ../results/mpm --out ../results/mpm

输出：mpm_all_runs.csv（每次运行一行）、mpm_summary.csv（各组的中位数）、mpm_fig9_sim_and_flow.png、mpm_readme_tables.md
"""
import argparse, os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

BLUE, ORANGE = "#1F5FA8", "#B85C12"
METHODS = ["FEM 轮廓", "FEM 轮廓+光流", "MPM 轮廓", "MPM 轮廓+光流"]
MLAB = {"FEM 轮廓": "FEM\n轮廓", "FEM 轮廓+光流": "FEM\n轮廓+光流", "MPM 轮廓": "MPM\n轮廓", "MPM 轮廓+光流": "MPM\n轮廓+光流"}
MCOL = {"FEM 轮廓": BLUE, "FEM 轮廓+光流": BLUE, "MPM 轮廓": ORANGE, "MPM 轮廓+光流": ORANGE}
SETS = [("gt_none", "真值几何"), ("sam3d_ffd", "SAM 3D 几何 + 尺度 + FFD")]
COLS = ["absE", "absnu", "v0_err", "scale_err", "cd_shape", "cd_traj_train", "cd_traj_future", "iou_novel_train", "iou_novel_future"]


def style():
    """图的通用设置：三档字号（9 / 8 / 7 pt）、只留左和下两条轴线、图例不加框、400 dpi。"""
    have = {f.name for f in font_manager.fontManager.ttflist}
    cjk = [n for n in ("Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "Microsoft YaHei", "SimHei", "WenQuanYi Zen Hei") if n in have]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": cjk + ["DejaVu Sans"], "axes.unicode_minus": False,
                         "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "regular",
                         "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "axes.grid": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def load(fem_csv, d):
    """四组运行并成一张表；method = 动力学 + 用了哪些损失。"""
    parts = []
    for path, sim, flow in ((fem_csv, "fem", "none"), (os.path.join(d, "fem_flow_metrics.csv"), "fem", None),
                            (os.path.join(d, "mpm_sil_metrics.csv"), "mpm", None), (os.path.join(d, "mpm_flow_metrics.csv"), "mpm", None)):
        if not os.path.exists(path):
            print("缺", path); continue
        t = pd.read_csv(path)
        if "sim" not in t:
            t["sim"] = sim
        if "flow" not in t:
            t["flow"] = flow
        t["sim"] = t["sim"].fillna(sim)
        t["flow"] = t["flow"].fillna("none")
        parts.append(t)
    pm = pd.concat(parts, ignore_index=True)
    pm["obj"] = pm["object"].str.replace("neohookean__", "")
    pm["method"] = pm.sim.str.upper() + " 轮廓" + np.where(pm.flow == "none", "", "+光流")
    pm["stopped"] = pm["stopped_early"].fillna(False).astype(bool) if "stopped_early" in pm else False
    pm["absE"] = pm.log10E_err.abs()                 # E 差多少个数量级
    pm["absnu"] = pm.nu_err.abs()
    pm["scale_err"] = 100 * (pm.s_align - 1).abs()   # 拟合后的静止形状还差多少尺度才对得上真值（%）
    # 发散的运行（最后的仿真里出现非有限值，轨迹指标是空的）：不进中位数，表里单独标出来
    pm["failed"] = pm.cd_traj_train.isna() | (pm["finite"].astype(str) == "False" if "finite" in pm else False)
    pm.loc[pm.failed, COLS] = np.nan
    return pm


def summary(pm):
    g = pm.groupby(["video", "setting", "method"])
    out = g[COLS].median().add_suffix("_median")
    out["absE_max"] = g.absE.max()
    out["absnu_max"] = g.absnu.max()
    out["n_runs"] = g.size()
    out["n_stopped"] = g.stopped.sum()
    out["n_failed"] = g.failed.sum()
    out["minutes_median"] = g.seconds.median() / 60
    return out.reset_index()


def paired(pm, video, setting, a, b, col):
    """同一批物体上，方法 b 减方法 a 的差（每个物体一个）。"""
    t = pm[(pm.video == video) & (pm.setting == setting)].pivot_table(index="obj", columns="method", values=col)
    if a not in t or b not in t:
        return pd.Series(dtype=float)
    return (t[b] - t[a]).dropna()


def fig9(pm, path):
    """数据集视频上四种做法的对比。行：几何设置；列：E 的误差、训练帧的轨迹误差、留出视角在之后各帧的 IoU。"""
    d = pm[pm.video == "dataset"]
    metrics = [("absE", "E 的误差（数量级）", "E 的误差"), ("cd_traj_train", "轨迹误差，训练帧（% 对角线）", "轨迹误差（训练帧）"),
               ("iou_novel_future", "留出视角 IoU，之后各帧", "留出视角 IoU（之后各帧）")]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9), sharex=True)
    rng = np.random.default_rng(0)
    for r, (setting, slab) in enumerate(SETS):
        for c, (col, ylab, ttl) in enumerate(metrics):
            ax = axes[r, c]
            t = d[d.setting == setting].pivot_table(index="obj", columns="method", values=col).reindex(columns=METHODS)
            st = d[d.setting == setting].pivot_table(index="obj", columns="method", values="stopped", aggfunc="max").reindex(columns=METHODS)
            for obj in t.index:                                   # 同一个物体在四种做法之间连一条细线
                ax.plot(range(len(METHODS)), t.loc[obj].values, color="#BDBDBD", lw=0.6, zorder=1)
            for j, m in enumerate(METHODS):
                v = t[m].dropna()
                if v.empty:
                    continue
                stp = st[m].reindex(v.index).fillna(0).astype(bool).values
                ax.scatter(np.full(len(v), j)[~stp], v.values[~stp], s=18, color=MCOL[m], zorder=3, linewidths=0)
                ax.scatter(np.full(len(v), j)[stp], v.values[stp], s=18, facecolors="white", edgecolors=MCOL[m], linewidths=0.9, zorder=3)
                ax.plot([j - 0.28, j + 0.28], [v.median()] * 2, color="black", lw=1.6, zorder=4, solid_capstyle="butt")
            ax.set_xticks(range(len(METHODS)))
            ax.set_xticklabels([MLAB[m] for m in METHODS])
            ax.set_xlim(-0.5, len(METHODS) - 0.5)
            if col == "iou_novel_future":
                ax.set_ylim(0, 1)
            elif col == "cd_traj_train":                           # 跨两个量级，用对数轴
                ax.set_yscale("log")
                ax.set_ylim(0.4, 90)
                ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20, 50]))
                ax.yaxis.set_major_formatter(FixedFormatter(["0.5", "1", "2", "5", "10", "20", "50"]))
                ax.yaxis.set_minor_locator(NullLocator())
            else:
                ax.set_ylim(-0.05, 1.35)                           # 下面留一点空，接近 0 的点不压在横轴上
            ax.set_ylabel(ylab)
            ax.text(-0.24, 1.06, "abcdef"[3 * r + c], transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="left")
            if c == 0:
                ax.set_title(slab)
            if r == 0:                                             # 每一列标一次方向
                ax.text(0.98, 0.97, "↑ 越大越好" if col.startswith("iou") else "↓ 越小越好", transform=ax.transAxes, ha="right", va="top", fontsize=7, color="#6B6B6B")
    fig.tight_layout(h_pad=1.4, w_pad=1.2)
    fig.savefig(path)
    return fig


def readme_tables(pm, sm, path):
    lines = []
    for video, vlab in (("dataset", "数据集视频"), ("twin", "孪生视频（由同一个仿真器、真值参数仿出）")):
        t = sm[sm.video == video]
        if t.empty:
            continue
        lines += [f"**{vlab}**（5 个物体的中位数；括号里是最大值）", "",
                  "| 几何 | 做法 | E 的误差（数量级） | ν 的误差 | 拟合后还差的尺度 % | 轨迹误差：训练帧 / 之后（%） | 留出视角 IoU：训练帧 / 之后 | 正常跑完 / 总数 | 用时（分钟） |", "|---|---|---|---|---|---|---|---|---|"]
        for setting, slab in SETS:
            for m in METHODS:
                r = t[(t.setting == setting) & (t.method == m)]
                if r.empty:
                    continue
                r = r.iloc[0]
                lines.append(f"| {slab} | {m} | {r.absE_median:.2f}（{r.absE_max:.2f}） | {r.absnu_median:.2f}（{r.absnu_max:.2f}） | {r.scale_err_median:.1f} | {r.cd_traj_train_median:.1f} / {r.cd_traj_future_median:.1f} | "
                             f"{r.iou_novel_train_median:.2f} / {r.iou_novel_future_median:.2f} | {int(r.n_runs - r.n_stopped - r.n_failed)} / {int(r.n_runs)} | {r.minutes_median:.0f} |")
        lines.append("")
    d = pm[pm.video == "dataset"].sort_values(["setting", "obj", "method"])
    lines += ["**每个物体辨识出的 E**（数据集视频；log10 差 = log10(E 辨识 / E 真值)）", "",
              "| 几何 | 物体 | E 真值 | " + " | ".join(METHODS) + " |", "|---|---|---|" + "---|" * len(METHODS)]
    for setting, slab in SETS:
        for obj, g in d[d.setting == setting].groupby("obj"):
            cells = []
            for m in METHODS:
                r = g[g.method == m]
                cells.append("—" if r.empty else "发散" if r.iloc[0].failed else f"{r.iloc[0].E_fit:.3g}（{r.iloc[0].log10E_err:+.2f}）" + ("†" if r.iloc[0].stopped else ""))
            lines.append(f"| {slab} | {obj} | {g.E_true.iloc[0]:.3g} | " + " | ".join(cells) + " |")
    lines += ["", "† 没跑满 250 次迭代。“发散”：仿真在最大子步数下仍然发散，这次运行作废，不进中位数。", ""]
    tw = pm[(pm.video == "twin") & (pm.setting == "gt_none")].sort_values(["obj", "method"])
    if len(tw):
        ms = [m for m in METHODS if m in set(tw.method)]
        lines += ["**孪生视频、真值几何：每个物体辨识出的 E 和 ν**（括号里是 E 的 log10 差）", "",
                  "| 物体 | E 真值 | ν 真值 | " + " | ".join(f"{m}：E" for m in ms) + " | " + " | ".join(f"{m}：ν" for m in ms) + " |", "|---|---|---|" + "---|" * (2 * len(ms))]
        for obj, g in tw.groupby("obj"):
            ce = [("—" if g[g.method == m].empty else f"{g[g.method == m].iloc[0].E_fit:.3g}（{g[g.method == m].iloc[0].log10E_err:+.3f}）") for m in ms]
            cn = [("—" if g[g.method == m].empty else f"{g[g.method == m].iloc[0].nu_fit:.3f}") for m in ms]
            lines.append(f"| {obj} | {g.E_true.iloc[0]:.3g} | {g.nu_true.iloc[0]:.3f} | " + " | ".join(ce) + " | " + " | ".join(cn) + " |")
        lines.append("")
    open(path, "w").write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fem", required=True, help="之前只用轮廓的 FEM 结果（fem_pipeline_metrics.csv）")
    ap.add_argument("--dir", required=True, help="放 fem_flow_metrics.csv、mpm_sil_metrics.csv、mpm_flow_metrics.csv 的目录")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    style()
    pm = load(a.fem, a.dir)
    pm = pm[pm.setting.isin([s for s, _ in SETS])]
    keep = ["obj", "video", "setting", "method", "sim", "flow", "failed", "E_true", "E_fit", "log10E_err", "nu_true", "nu_fit", "v0_err", "s_fit", "s_align", "cd_shape",
            "cd_traj_train", "cd_traj_future", "iou_ref_train", "iou_novel_train", "iou_novel_future", "final_loss", "n_iters_done", "stopped", "n_sub_final", "seconds"]
    pm[[k for k in keep if k in pm]].sort_values(["video", "setting", "obj", "method"]).to_csv(os.path.join(a.out, "mpm_all_runs.csv"), index=False)
    sm = summary(pm)
    sm.to_csv(os.path.join(a.out, "mpm_summary.csv"), index=False)
    readme_tables(pm, sm, os.path.join(a.out, "mpm_readme_tables.md"))
    print(sm[["video", "setting", "method", "n_runs", "n_stopped", "n_failed", "absE_median", "absE_max", "absnu_median", "scale_err_median", "cd_traj_train_median", "cd_traj_future_median", "iou_novel_train_median", "iou_novel_future_median", "minutes_median"]].round(3).to_string(index=False))
    for setting, _ in SETS:
        for a_, b_ in (("FEM 轮廓", "MPM 轮廓"), ("MPM 轮廓", "MPM 轮廓+光流"), ("FEM 轮廓", "FEM 轮廓+光流")):
            for col in ("absE", "cd_traj_train", "iou_novel_future"):
                dv = paired(pm, "dataset", setting, a_, b_, col)
                if len(dv):
                    print(f"{setting}: {b_} − {a_}，{col}：中位数 {dv.median():+.3f}，变好的物体 {(dv > 0).sum() if col.startswith('iou') else (dv < 0).sum()} / {len(dv)}")
    fig = fig9(pm, os.path.join(a.out, "mpm_fig9_sim_and_flow.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
