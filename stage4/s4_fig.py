"""Stage 4 figures (cloud, CPU). PNG, 180 mm wide, 7-8 pt text, in ~/r2s_pokeflex/stage4/out.
    python s4_fig.py const CV TAG1 TAG2 ...   instantaneous and fast-relaxed (x (1 - g1)) constitutive curves of candidates of an4_cv4_*.json CV:
                                              uniaxial strain (lateral stretch 1) in compression and tension, simple shear (one tet per state, s4_var.k_tets_v4 on CPU)
    python s4_fig.py curves CV BEST REF ARCH...   force-depth of the 22 dev pokes, measured and the two candidates (each x its own c)
    python s4_fig.py steps                    B0, B1, B2 objective summaries and B3 per-take scatter
    python s4_fig.py drops G1NAME ENSNAME     4C: post-bounce v_z, |v_h| against g1 with data and tolerances; ensemble bands
"""
import os, sys, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HOME = os.path.expanduser("~/r2s_pokeflex"); S4 = HOME + "/stage4"; OUT = S4 + "/out"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
                     "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False})
MM = 1 / 25.4; MODE = sys.argv[1]
COL = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
TAKES = (1, 2, 3, 4, 5, 8)


def L(f):
    return json.load(open(f"{OUT}/{f}"))


def label(cd):
    if int(cd.get("law", 0)) == 0:
        return f"hyperfoam α={cd['ha']:g}, g₂={cd.get('g2', 0):g}"
    s = f"separable εp={cd['ha']:g}, η={cd.get('eta', 0):g}, d={cd.get('dd', 0):g}"
    if cd.get("hh", 1.0) < 1:
        s += f", H={cd['hh']:g}, s={cd['hs']:g}"
    return s + f", g₂={cd.get('g2', 0):g}"


if MODE == "const":
    sys.path[:0] = [S4, HOME + "/stage3", HOME + "/stage2", HOME + "/phys"]
    import warp as wp
    wp.config.quiet = True
    import s4_var as S4V
    d = "cpu"; Xr = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]]); VOL = 1e-6 / 6
    z = lambda shape, dt_: wp.zeros(shape, dtype=dt_, device=d)

    def P_of(cd, Fs):
        n = len(Fs); law = int(cd.get("law", 0)); hmu, ha = float(cd["hmu"]), float(cd["ha"])
        et = float(cd.get("rt", 1.0)) * hmu * (1.0 / ha + cd.get("eta", 0.0)) if law == 1 else None
        ti = np.zeros(n, np.int32); LA = S4V.law_arrays(1, ti, d, law, cd.get("eta", 0.0), cd.get("dd", 0.0), et, 1.0, 1.0, hmu, ha)
        T = wp.array(np.arange(4 * n).reshape(n, 4).astype(np.int32), dtype=wp.int32, device=d)
        Dmi = wp.array(np.repeat(100.0 * np.eye(3)[None], n, 0), dtype=wp.mat33d, device=d); vol = wp.array(np.full(n, VOL), dtype=wp.float64, device=d)
        x = np.concatenate([Xr @ F.T for F in Fs]); f = z(4 * n, wp.vec3d); erec = z((1, 1, 2), wp.float64)
        wp.launch(S4V.k_tets_v4, dim=n, inputs=[wp.array(x, dtype=wp.vec3d, device=d), T, Dmi, vol, wp.float64(0), wp.float64(0), wp.float64(1), 0,
                                               wp.array(np.zeros((n, 1)), dtype=wp.float64, device=d), wp.array([0.0], dtype=wp.float64, device=d),
                                               wp.array([0.0], dtype=wp.float64, device=d), z(n, wp.mat33d), z((n, 1), wp.mat33d), f,
                                               wp.array(np.full(n, 1e9), dtype=wp.float64, device=d), z(n, wp.int32), wp.array(np.full(n, 1e9), dtype=wp.float64, device=d), 0, 1,
                                               wp.array(np.full(n, hmu), dtype=wp.float64, device=d), wp.array(np.full(n, ha), dtype=wp.float64, device=d), wp.float64(0.05),
                                               z(1, wp.float64), z(n, wp.float64), z(n, wp.int32), erec, 0, 1, LA["law"], LA["eta"], LA["dd"], LA["et"], LA["hh"], LA["hs"],
                                               LA["wmax"], LA["kap"]], device=d)
        fa = f.numpy().reshape(n, 4, 3); return -np.transpose(fa[:, 1:], (0, 2, 1)) / (100.0 * VOL)
    cv = L(sys.argv[2]); tags = sys.argv[3:]; lam_c = np.linspace(1.0, 0.15, 120); lam_t = np.linspace(1.0, 1.5, 60); gam = np.linspace(0, 1.0, 80); rows = {}
    fig, axs = plt.subplots(1, 3, figsize=(180 * MM, 60 * MM))
    for k, t in enumerate(tags):
        r_ = cv["cands"][t]; cd = dict(r_["cand"]); cd["hmu"] = cd["hmu"] * r_["c"]; g1 = cd.get("g1", 0.4)
        Pc = P_of(cd, [np.diag([1, 1, l]) for l in lam_c])[:, 2, 2]; Pt = P_of(cd, [np.diag([1, 1, l]) for l in lam_t])[:, 2, 2]
        Ps = P_of(cd, [np.eye(3) + g * np.outer([1, 0, 0], [0, 1, 0]) for g in gam])[:, 0, 1]
        rows[t] = dict(cand=cd, lam_c=lam_c, P_c_kPa=Pc / 1e3, lam_t=lam_t, P_t_kPa=Pt / 1e3, gamma=gam, P12_kPa=Ps / 1e3, g1=g1)
        for ax, xx, yy in ((axs[0], 1 - lam_c, -Pc), (axs[1], (lam_t - 1)[1:], Pt[1:]), (axs[2], gam[1:], Ps[1:])):
            ax.plot(xx, yy / 1e3, color=COL[k], lw=1.2, label=label(cd)); ax.plot(xx, (1 - g1) * yy / 1e3, color=COL[k], lw=0.9, ls="--")
    axs[1].set_yscale("log"); axs[2].set_yscale("log"); axs[1].set_ylabel("nominal stress (kPa, log scale)")
    axs[0].set_xlabel("compressive strain 1 − λ"); axs[0].set_ylabel("nominal stress (kPa)"); axs[0].set_title("Uniaxial strain, compression", loc="left"); axs[0].set_ylim(0, None)
    axs[1].set_xlabel("tensile strain λ − 1"); axs[1].set_title("Uniaxial strain, tension", loc="left")
    axs[2].set_xlabel("shear γ"); axs[2].set_title("Simple shear, P₁₂", loc="left")
    h = [Line2D([], [], color=COL[k], label=label(rows[t]["cand"])) for k, t in enumerate(tags)] + [Line2D([], [], color="gray", ls="--", label="dashed: × (1 − g₁), after the fast branch relaxes")]
    axs[0].set_ylim(0, min(axs[0].get_ylim()[1], 120))
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.0, -0.16), ncol=2, fontsize=6.5); fig.tight_layout(); fig.savefig(f"{OUT}/fig4b_const.png"); plt.close(fig)
    json.dump(rows, open(f"{OUT}/const4b.json", "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)); print("const", tags)

elif MODE == "curves":
    cv = L(sys.argv[2]); best, ref = sys.argv[3], sys.argv[4]; arch = sys.argv[5:]; A = []
    for g in arch:
        A += [o for o in L(f"arch4_{g}.json") if o["tag"] in (best, ref) and not o.get("failed") and o["take"] in TAKES]
    cs = {t: cv["cands"][t]["c"] for t in (best, ref)}; npk = max(len({o["poke"] for o in A if o["take"] == n}) for n in TAKES)
    fig, axs = plt.subplots(len(TAKES), npk, figsize=(180 * MM, 200 * MM), sharex=True, sharey=True)
    for r_, n in enumerate(TAKES):
        pks = sorted({o["poke"] for o in A if o["take"] == n})
        for k in range(npk):
            ax = axs[r_, k]
            if k >= len(pks):
                ax.axis("off"); continue
            for t, colr, lw in ((ref, "#999999", 0.9), (best, "#1f77b4", 1.1)):
                o = [o for o in A if o["take"] == n and o["poke"] == pks[k] and o["tag"] == t][0]; dep = np.array(o["dep"]); kd = o["kd"]; F = cs[t] * np.array(o["Fs0"])
                ax.plot(dep[:kd + 1], F[:kd + 1], color=colr, lw=lw); ax.plot(dep[kd:], F[kd:], color=colr, lw=lw, ls="--")
            ax.plot(dep[:kd + 1], np.array(o["Fm"])[:kd + 1], color="k", lw=1.1); ax.plot(dep[kd:], np.array(o["Fm"])[kd:], color="k", lw=1.1, ls="--")
            ax.set_title(f"T{n} poke {pks[k]}" + ("  (dent valid)" if o.get("dent_valid") else ""), loc="left", fontsize=7)
            if r_ == len(TAKES) - 1:
                ax.set_xlabel("depth (mm)")
            if k == 0:
                ax.set_ylabel("force (N)")
    free = [axs[r_, k] for r_, n in enumerate(TAKES) for k in range(npk) if k >= len({o["poke"] for o in A if o["take"] == n})]
    hl = [Line2D([], [], color="k", label="measured (Δ̂ aligned)"), Line2D([], [], color="#1f77b4", label=f"{label(cv['cands'][best]['cand'])} × c"),
          Line2D([], [], color="#999999", label=f"stage 3 best on g4 × c"), Line2D([], [], color="gray", ls="--", label="dashed: unloading")]
    (free[0].legend(handles=hl, loc="center", fontsize=6.5) if free else fig.legend(handles=hl, loc="lower center", ncol=2))
    fig.suptitle("Force against depth, 22 development pokes (new depth definition, g4 mesh)", x=0.01, ha="left", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4b_curves.png"); plt.close(fig)
    # dent: simulated minus measured ring height (median over each 5 mm ring), valid pokes
    V = [o for o in A if o.get("dent_valid")]; rr = np.arange(2.5, 100, 5.0)
    fig, axs = plt.subplots(1, 2, figsize=(180 * MM, 58 * MM), sharey=True)
    for ax, t in zip(axs, (ref, best)):
        for o in [o for o in V if o["tag"] == t]:
            y = np.array(o["prof_rings_mm"], float); ax.plot(rr[:len(y)], y, lw=0.8, color="#1f77b4" if t == best else "#777777", alpha=0.8)
        ax.axhline(0, color="k", lw=0.6); ax.axvspan(50, 80, color="#eeeeee", zorder=0); ax.set_xlabel("distance from the deepest tip point (mm)")
        dv = [o["prof"] for o in V if o["tag"] == t]; ax.set_title(("stage 3 best on g4" if t == ref else label(cv["cands"][t]["cand"])) + f"\nmean |50–80 mm| {np.mean(np.abs(dv)):.1f} mm, n = {len(dv)}", loc="left", fontsize=7)
    axs[0].set_ylabel("simulated − measured surface height (mm)"); fig.tight_layout(); fig.savefig(f"{OUT}/fig4b_dent.png"); plt.close(fig); print("curves", best, ref)

elif MODE == "steps":
    fig, axs = plt.subplots(2, 2, figsize=(180 * MM, 120 * MM))
    S0 = L("an4_screen_b02_bg42.json"); ax = axs[0, 0]
    for k, g2 in enumerate((0.0, 0.05, 0.10)):
        T = sorted([t for t in S0["cands"] if t.startswith("a") and abs(S0["cands"][t]["cand"]["g2"] - g2) < 1e-9], key=lambda t: S0["cands"][t]["cand"]["ha"])
        ax.plot([S0["cands"][t]["cand"]["ha"] for t in T], [S0["cands"][t]["J"] for t in T], marker="o", ms=3, color=COL[k], label=f"g₂ = {g2:g}")
    ax.scatter([12.5], [S0["cands"]["s3best"]["J"]], marker="*", s=60, color="k", zorder=3, label="stage 3 best (α 12.5, g₂ 0.05)")
    ax.set_xlabel("α"); ax.set_ylabel("J (6 takes)"); ax.set_title("B0: hyperfoam, larger α", loc="left"); ax.legend(fontsize=6.5)
    S1 = L("an4_screen_b12_bg42_b02.json"); ax = axs[0, 1]; T = sorted(S1["cands"], key=lambda t: S1["cands"][t]["J"])
    ax.barh(range(len(T)), [S1["cands"][t]["J"] for t in T], color=["#1f77b4" if t.startswith("e") else "#999999" for t in T])
    ax.set_yticks(range(len(T))); ax.set_yticklabels(T, fontsize=6); ax.invert_yaxis(); ax.set_xlabel("J (T1 + T8)"); ax.set_title("B1: separable foam shape (grey: references)", loc="left")
    S2 = L("an4_screen_b22_bg42_b12.json"); ax = axs[1, 0]; T = sorted(S2["cands"], key=lambda t: S2["cands"][t]["J"])[:12]
    ax.barh(range(len(T)), [S2["cands"][t]["J"] for t in T], color=["#1f77b4" if t.startswith("H") else "#999999" for t in T])
    ax.set_yticks(range(len(T))); ax.set_yticklabels(T, fontsize=6); ax.invert_yaxis(); ax.set_xlabel("J (T1 + T8)"); ax.set_title("B2: hysteresis H, s (12 best, grey: references)", loc="left")
    cvf = sys.argv[2] if len(sys.argv) > 2 else None; ax = axs[1, 1]
    if cvf:
        C = L(cvf)["cands"]; T = sorted(C, key=lambda t: C[t]["J"])
        for k, t in enumerate(T[:6]):
            ax.plot(range(6), [C[t]["per_take_J"][str(n)] for n in TAKES], marker="o", ms=3, lw=1, color=COL[k % len(COL)], label=t)
        ax.set_xticks(range(6)); ax.set_xticklabels([f"T{n}" for n in TAKES]); ax.set_ylabel("J per take"); ax.set_title("B3: per-take objective", loc="left"); ax.legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4b_steps.png"); plt.close(fig); print("steps")

elif MODE == "drops":
    G = L(f"an4_g1_{sys.argv[2]}.json"); D = L(f"an4_drop_{sys.argv[2]}.json")["data"]; E = L(f"an4_ens_{sys.argv[3]}.json") if len(sys.argv) > 3 else None
    fig, axs = plt.subplots(1, 3, figsize=(180 * MM, 58 * MM)); g1 = [r["g1"] for r in G["table"]]
    for k, d in enumerate(G["drops"]):
        dd = str(d)
        for ax, key, dk, tol in ((axs[0], "vz", "vz_b", 0.10), (axs[1], "vh", "vh_b", 0.20), (axs[2], "wb", "wb_abs", None)):
            ax.plot(g1, [r[key][dd] for r in G["table"]], marker="o", ms=3, color=COL[k], label=f"D{d}"); y0 = D[f"D{d}"][dk]
            ax.axhline(y0, color=COL[k], lw=0.7, ls=":")
            if tol:
                ax.axhspan(y0 - tol, y0 + tol, color=COL[k], alpha=0.08, lw=0)
    axs[0].set_ylabel("post-bounce v_z (m/s)"); axs[1].set_ylabel("post-bounce |v_h| (m/s)"); axs[2].set_ylabel("post-bounce |ω| (rad/s)")
    for ax in axs:
        ax.set_xlabel("g₁ (fast Prony amplitude, τ₁ = 3 ms)")
    axs[0].set_title("dotted: measured; band: tolerance", loc="left", fontsize=7); axs[2].set_title("spin (reported, not fitted)", loc="left", fontsize=7); axs[0].legend(fontsize=6.5)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4c_g1.png"); plt.close(fig)
    if E:
        fig, axs = plt.subplots(1, 3, figsize=(180 * MM, 52 * MM))
        for ax, key, nm in zip(axs, ("wb_abs", "vz_b", "vh_b"), ("|ω| (rad/s)", "v_z (m/s)", "|v_h| (m/s)")):
            for k, d in enumerate(sorted(E["drops"], key=int)):
                b = E["drops"][d][key]; v = np.array(b["values"]); x = k + 1
                ax.plot([x, x], [b["q05"], b["q95"]], color=COL[k], lw=4, alpha=0.35, solid_capstyle="butt"); ax.scatter(np.full(len(v), x) + np.linspace(-0.12, 0.12, len(v)), v, s=5, color=COL[k])
                ax.scatter([x + 0.25], [b["data"]], marker="D", s=18, color="k", zorder=3)
            ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["D1", "D2", "D3"]); ax.set_ylabel(nm)
        axs[0].set_title("16 members per drop; bar 5–95 %; black: measured", loc="left", fontsize=7)
        fig.tight_layout(); fig.savefig(f"{OUT}/fig4c_ens.png"); plt.close(fig)
    print("drops figs")
