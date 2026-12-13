"""Stage 1B figures from the compact curve export (curves1b.json)."""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import glob as _glob, os, pathlib
_plugins = os.environ.get("HOME", "") + "/.claude/plugins/synced/*"
_hf = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py")]
try:
    exec(pathlib.Path(max(_hf, key=os.path.getctime)).read_text(encoding="utf-8"))
    apply_figure_style(sizes=(9, 8, 7))
except Exception:
    print("figure helpers not loaded"); panel_letter = lambda ax, l, **k: ax.text(-0.16, 1.03, l, transform=ax.transAxes, fontweight="bold", fontsize=9)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

D = json.load(open(sys.argv[1])); out = sys.argv[2]
TITLE = {"T1p3": "T1 第 3 戳（中心）", "T3p5": "T3 第 5 戳（圆角）"}
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False; plt.rcParams["font.family"] = "sans-serif"
FAM = [("u9_f0_w2", "9 mm", "#9ecae1"), ("r45_f0_w2", "4.5 mm", "#4292c6"), ("r30_f0_w2", "3 mm", "#08306b")]
EXTRA = [("r30_f2_w2", "3 mm + 2 mm 圆角", "#d95f02", "--"), ("r30_f0_w4", "3 mm, wc×2", "#7570b3", ":")]
arr = lambda v: np.array([np.nan if x is None else x for x in v], float)

# ---------------------------------------------------------------- figure A: force-depth and dent profile
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
for col, t in enumerate(("T1p3", "T3p5")):
    d = D[t]; dep = arr(d["dep"]); ax = axs[0, col]
    for nm, lab, ls, c in (("Fm_D0", "实测 Δ = 0", "-", "0.0"), ("Fm_Dhat", "实测 Δ = 14 ms", "-", "0.45"), ("Fm_D2f", "实测 Δ = 2 帧", "-", "0.75")):
        ax.plot(dep, arr(d[nm]), ls, color=c, lw=1.6 if nm == "Fm_Dhat" else 1.0, label=lab)
    for k, lab, c in FAM:
        if k in d:
            ax.plot(dep, arr(d[k]["F"]), color=c, lw=1.2, label="仿真 " + lab)
    for k, lab, c, ls in EXTRA:
        if k in d:
            ax.plot(dep, arr(d[k]["F"]), ls, color=c, lw=1.0, label="仿真 " + lab)
    ax.set_xlabel("压入深度（mm）"); ax.set_ylabel("杆的竖直力（N）"); ax.set_title(TITLE[t], loc="left"); ax.set_xlim(left=-5); ax.set_ylim(bottom=-3)
    if col == 0:
        ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    panel_letter(ax, "ab"[col])
    ax = axs[1, col]; e = arr(D["edges"]); rc = 0.5 * (e[:-1] + e[1:])
    ax.axvspan(50, 80, color="0.92", zorder=0)
    ax.plot(rc, arr(d["prof_data"]), "o-", color="0.0", ms=2.5, lw=1.0, label="实测")
    for k, lab, c in FAM:
        if k in d:
            ax.plot(rc, arr(d[k]["prof"]), color=c, lw=1.2, label="仿真 " + lab)
    if "r30_f2_w2" in d:
        ax.plot(rc, arr(d["r30_f2_w2"]["prof"]), "--", color="#d95f02", lw=1.0, label="仿真 3 mm + 圆角")
    ax.set_xlabel("到戳点的水平距离（mm）"); ax.set_ylabel("表面高度环中位数（mm）"); ax.set_title("最深帧的坑形（灰带：50–80 mm）", loc="left")
    if col == 0:
        ax.legend(frameon=False, fontsize=6.5, loc="lower left", bbox_to_anchor=(0.22, 0.02))
    panel_letter(ax, "cd"[col])
fig.tight_layout(); fig.savefig(out + "_A.png", dpi=200)

# ---------------------------------------------------------------- figure B: inversion volume and stick force split
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4))
for col, t in enumerate(("T1p3", "T3p5")):
    d = D[t]; ax = axs[0, col]
    i0, i1, kd = d["u9_f0_w2"]["f0"]
    for k, lab, c in FAM:
        if k in d:
            v = arr(d[k]["inv"]); ax.plot(np.arange(i0, i0 + len(v)), v, color=c, lw=1.2, label=lab)
    for k, lab, c, ls in EXTRA:
        if k in d:
            v = arr(d[k]["inv"]); ax.plot(np.arange(i0, i0 + len(v)), v, ls, color=c, lw=1.0, label=lab)
    ax.axvline(kd, color="0.6", lw=0.8, ls=":"); ax.set_xlabel("帧（30 fps）"); ax.set_ylabel("反转单元体积（ml）"); ax.set_title(TITLE[t] + "：单元反转", loc="left")
    if col == 0:
        ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    panel_letter(ax, "ab"[col])
    ax = axs[1, col]; k = "r30_f0_w2" if "r30_f0_w2" in d else "u9_f0_w2"; q = d[k]; fr = np.arange(i0, i0 + len(arr(q["Fend_nz"])))
    ax.plot(fr, arr(q["Fend_nz"]), color="#08306b", lw=1.2, label="端面法向（竖直分量）")
    ax.plot(fr, arr(q["Fend_tz"]), color="#4292c6", lw=1.0, ls="--", label="端面摩擦（竖直分量）")
    ax.plot(fr, arr(q["Fside_mag"]), color="#d95f02", lw=1.0, label="侧壁法向（各节点大小之和）")
    ax.plot(fr, arr(d["Fm_Dhat"]), color="0.45", lw=1.0, label="实测（Δ = 14 ms）")
    ax.axvline(kd, color="0.6", lw=0.8, ls=":"); ax.set_xlabel("帧（30 fps）"); ax.set_ylabel("力（N）"); ax.set_title("杆力分解（3 mm 网格）", loc="left")
    if col == 0:
        ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    panel_letter(ax, "cd"[col])
fig.tight_layout(); fig.savefig(out + "_B.png", dpi=200)
print("saved")
