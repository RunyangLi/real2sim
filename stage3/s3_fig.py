"""Stage 3 figures (CPU). python s3_fig.py 3c CVNAME BESTTAG ARCH1 [ARCH2 ...]  |  python s3_fig.py 3a
Figures are saved in out/ as PNG (180 mm wide, 7-9 pt text)."""
import os, sys, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = os.path.expanduser("~/r2s_pokeflex/stage3/out")
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
MM = 1 / 25.4
MODE = sys.argv[1]

if MODE == "3c":
    cvname, best = sys.argv[2], sys.argv[3]; arch = sys.argv[4:]
    cv = json.load(open(f"{OUT}/an_cv_{cvname}.json")); C = cv["cands"]
    # ---------------------------------------------------------------- objective over (alpha, g2)
    fig, axs = plt.subplots(1, 2, figsize=(180 * MM, 62 * MM), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]; al = np.array([C[t]["ha"] for t in C]); g2 = np.array([C[t]["g2"] for t in C]); J = np.array([C[t]["J"] for t in C])
    sc = ax.scatter(al, g2, c=J, s=110, cmap="viridis_r", edgecolors="k", linewidths=0.4, vmin=J.min(), vmax=np.percentile(J, 90))
    for a, g, j in zip(al, g2, J):
        ax.annotate(f"{j:.1f}", (a, g), xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=6.5)
    ib = list(C).index(best); ax.scatter([al[ib]], [g2[ib]], s=230, facecolors="none", edgecolors="#d62728", linewidths=1.4)
    from collections import Counter
    fc = Counter((f["ha"], f["g2"]) for f in cv["folds"]); fold_txt = "; ".join(f"α={a:g}, g₂={g:g}: {k}/6 folds" for (a, g), k in fc.items())
    ax.text(0.02, 0.97, f"red ring: lowest J on all takes\nleave-one-take-out choice — {fold_txt}", transform=ax.transAxes, va="top", fontsize=6.5, color="#d62728")
    ax.set_xlabel("α (hyperfoam exponent)"); ax.set_ylabel("g₂ (slow Prony amplitude, τ₂ = 0.3 s)"); ax.set_xlim(3.8, 14.2); ax.set_ylim(-0.07, 0.45)
    ax.set_title("Objective J over 22 pokes, 6 takes (lower = better)", loc="left"); cb = fig.colorbar(sc, ax=ax, pad=0.02); cb.set_label("J")
    ax = axs[1]; tags = sorted(C, key=lambda t: C[t]["J"])[:4]
    for t in tags:
        ax.plot([1, 2, 3, 4, 5, 8], [C[t]["per_take_J"][str(n)] for n in (1, 2, 3, 4, 5, 8)], marker="o", ms=3, lw=1, label=f"α={C[t]['ha']:g}, g₂={C[t]['g2']:g}")
    ax.set_xticks([1, 2, 3, 4, 5, 8]); ax.set_xticklabels([f"T{n}" for n in (1, 2, 3, 4, 5, 8)]); ax.set_ylabel("J per take"); ax.set_title("Four best candidates, by take", loc="left")
    ax.legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, -0.22), ncol=2); fig.tight_layout(); fig.savefig(f"{OUT}/fig3c_profile.png"); plt.close(fig)
    # ---------------------------------------------------------------- force-depth curves of every development poke at the best parameters
    A = []
    for g in arch:
        A += [o for o in json.load(open(f"{OUT}/arch_{g}.json")) if o["tag"] == best]
    c = C[best]["c"]; takes = (1, 2, 3, 4, 5, 8); npk = max(sum(1 for o in A if o["take"] == n) for n in takes)
    fig, axs = plt.subplots(len(takes), npk, figsize=(180 * MM, 200 * MM), sharex=True, sharey=True)
    for r_, n in enumerate(takes):
        P = sorted([o for o in A if o["take"] == n], key=lambda o: o["poke"])
        for k in range(npk):
            ax = axs[r_, k]
            if k >= len(P):
                ax.axis("off"); continue
            o = P[k]; dep = np.array(o["dep"]); kd = o["kd"]
            ax.plot(dep[:kd + 1], np.array(o["Fm"])[:kd + 1], color="k", lw=1.1); ax.plot(dep[kd:], np.array(o["Fm"])[kd:], color="k", lw=1.1, ls="--")
            ax.plot(dep[:kd + 1], c * np.array(o["Fs0"])[:kd + 1], color="#1f77b4", lw=1.1); ax.plot(dep[kd:], c * np.array(o["Fs0"])[kd:], color="#1f77b4", lw=1.1, ls="--")
            ax.set_title(f"T{n} poke {o['poke']}" + ("  (dent valid)" if o.get("dent_valid") else ""), loc="left", fontsize=7)
            if r_ == len(takes) - 1:
                ax.set_xlabel("depth (mm)")
            if k == 0:
                ax.set_ylabel("force (N)")
    from matplotlib.lines import Line2D
    free = [axs[r_, k] for r_, n in enumerate(takes) for k in range(npk) if k >= sum(1 for o in A if o["take"] == n)][0]
    free.legend(handles=[Line2D([], [], color="k", label="measured (Δ̂ aligned)"), Line2D([], [], color="#1f77b4", label="simulated × c (c from all takes)"),
                         Line2D([], [], color="gray", ls="--", label="dashed: unloading")], frameon=False, loc="center", fontsize=7)
    fig.suptitle(f"Best fit α={C[best]['ha']:g}, g₂={C[best]['g2']:g}, μ_eq={C[best]['mu_eq_kPa']:.1f} kPa: force against depth, 22 development pokes", x=0.01, ha="left", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3c_curves.png"); plt.close(fig)
    # ---------------------------------------------------------------- dent profiles (rings 0-100 mm) of the valid pokes
    V = [o for o in A if o.get("dent_valid")]; rr = np.arange(2.5, 100, 5.0)
    fig, ax = plt.subplots(figsize=(150 * MM, 62 * MM))
    for o in V:
        ax.plot(rr, o["prof_rings_mm"], marker="o", ms=2.5, lw=1, label=f"T{o['take']} poke {o['poke']}: 50–80 mm median {o['prof']:+.1f} mm")
    ax.axvspan(50, 80, color="0.9", zorder=0); ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xlabel("ring radius around the deepest tip position (mm)"); ax.set_ylabel("simulated − measured\nring median height (mm)")
    ax.set_title("Dent shape at the deepest frame (valid pokes)", loc="left"); ax.legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), ncol=1); fig.tight_layout(); fig.savefig(f"{OUT}/fig3c_dent.png"); plt.close(fig)
    print("figs done")
