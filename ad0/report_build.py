"""Figures, videos and 3D-viewer data for the ad0 report.  python report_build.py VIZ_DIR OUT_DIR AD0_DIR
VIZ_DIR: out/viz of viz_export.py (case_*.npz, common.npz, run jsons and logs); AD0_DIR: folder with ad_geom.py."""
import os, sys, json, re, base64, time, shutil, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import TwoSlopeNorm
VIZ, OUT, AD0 = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True); sys.path.insert(0, AD0)
import ad_geom as G
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
                     "axes.titleweight": "normal", "savefig.dpi": 200, "savefig.bbox": "tight", "xtick.direction": "out", "ytick.direction": "out"})
T0 = time.time(); log = lambda s: print(f"[{time.time() - T0:6.1f} s] {s}", flush=True)
com = dict(np.load(f"{VIZ}/common.npz")); tri = com["tri"].astype(np.int64); NP = 4; fps = float(com["fps"]); sigF = float(com["sig_F"]); mu_t = float(com["mu_true"]); nu_t = float(com["nu_true"])
CASES = ["truth", "C_start", "C_twostage", "C_joint_cold", "C_joint_warm", "A_start", "A_twostage", "A_joint_cold", "A_joint_warm"]
D = {c: dict(np.load(f"{VIZ}/case_{c}.npz")) for c in CASES}
COL = {"truth": "#111111", "start": "#9a9a9a", "twostage": "#2f6db5", "joint_cold": "#8a5a9e", "joint_warm": "#ff4a1c"}
LAB = {"truth": "truth", "start": "start", "twostage": "two-stage", "joint_cold": "joint, cold start", "joint_warm": "joint, warm start"}
DASH = {"truth": "-", "start": (0, (2, 2)), "twostage": "-", "joint_cold": (0, (5, 2)), "joint_warm": "-"}
meth = lambda c: c.split("_", 1)[1] if c != "truth" else "truth"
nfr = [len(com[f"tips_{p}"]) for p in range(NP)]
fit_t = lambda p: np.arange(nfr[p]) / fps


def mat_str(c):
    th = D[c]["theta"]; mu = np.exp(th[0]); return f"μ {100 * (mu / mu_t - 1):+.1f} %, ν {th[1]:.3f}" if c != "truth" else f"μ {mu / 1e3:.1f} kPa, ν {th[1]:.2f}"


# ---------------------------------------------------------------- shape errors (rigid alignment, signed distance of the true nodes to the fitted surface)
def kabsch(X, Y):
    ca, cb = X.mean(0), Y.mean(0); U, _, Vt = np.linalg.svd((X - ca).T @ (Y - cb)); d = np.sign(np.linalg.det(U @ Vt)); R = (U @ np.diag([1.0, 1.0, d]) @ Vt).T
    return (X - ca) @ R.T + cb


Xt = D["truth"]["shape"].astype(float); ERR = {"truth": np.zeros(len(Xt))}
for c in CASES[1:]:
    Xa = kabsch(D[c]["shape"].astype(float), Xt); cor = G.correspond(Xa, tri, Xt); ERR[c] = G.pc_residual(Xa, tri, Xt, cor) * 1e3
near = np.zeros(len(Xt), bool); R0 = com["R0"]; tp = com["tp"]; contact_body = []
for p in range(3):
    F = com[f"Fobs_{p}"]; k = int(np.argmax(F > 0.1 * F.max())); cb = (com[f"tips_{p}"][k] - tp) @ R0; contact_body.append(cb); near |= np.linalg.norm(Xt - cb, axis=1) < 0.025
for c in CASES[1:]:
    log(f"shape error {c}: rms {np.sqrt((ERR[c] ** 2).mean()):.3f} mm, near the pokes {np.sqrt((ERR[c][near] ** 2).mean()):.3f} mm, max {np.abs(ERR[c]).max():.3f} mm")


# ---------------------------------------------------------------- simple flat-shaded mesh renderer (orthographic, painter's order)
def camera(d, center, half):
    d = d / np.linalg.norm(d); w = -d; r = np.cross(w, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, w); return dict(d=d, r=r, u=u, c=np.asarray(center, float), h=half)


def fit_camera(d, pts, pad=1.05, yfrac=None):
    """Camera looking along d whose view just holds pts. yfrac: vertical half-extent as a fraction of the horizontal one (None: fit the points)."""
    cam = camera(d, pts.mean(0), 1.0); q = (pts - cam["c"]) @ np.stack([cam["r"], cam["u"]], 1)
    c = cam["c"] + 0.5 * (q[:, 0].min() + q[:, 0].max()) * cam["r"] + 0.5 * (q[:, 1].min() + q[:, 1].max()) * cam["u"]
    wx, wy = 0.5 * np.ptp(q[:, 0]), 0.5 * np.ptp(q[:, 1])
    if yfrac is None:
        half, yfrac = wx * pad, wy / wx
    else:
        half = max(wx, wy / yfrac) * pad
    cam = camera(d, c, half); cam.update(ylo=yfrac, yhi=yfrac); return cam


def rod_mesh(tip, ax, rad, re, L=0.075, n=40):
    ax = ax / np.linalg.norm(ax); a = np.cross(ax, [1.0, 0, 0]); a = a if np.linalg.norm(a) > 0.1 else np.cross(ax, [0, 1.0, 0]); a /= np.linalg.norm(a); b = np.cross(ax, a)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False); ring = lambda r, h: tip + h * ax + r * (np.outer(np.cos(th), a) + np.outer(np.sin(th), b))
    rings = [ring(rad - re + re * np.sin(t), re - re * np.cos(t)) for t in np.linspace(0, np.pi / 2, 5)] + [ring(rad, L)]
    V = np.concatenate(rings + [tip[None], (tip + L * ax)[None]]); F = []
    for i in range(len(rings) - 1):
        for j in range(n):
            a0, a1, b0, b1 = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n; F += [[a0, a1, b0], [a1, b1, b0]]
    c0, c1 = len(V) - 2, len(V) - 1; lr = (len(rings) - 1) * n
    F += [[c0, (j + 1) % n, j] for j in range(n)] + [[c1, lr + j, lr + (j + 1) % n] for j in range(n)]
    return V, np.array(F)


def shade(V, F, cam, rgb):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    l = cam["d"] + 0.6 * np.array([0, 0, 1.0]) + 0.35 * cam["r"]; l /= np.linalg.norm(l)
    vis = n @ cam["d"] > 0; k = 0.38 + 0.62 * np.clip(n @ l, 0, 1); rgb = np.broadcast_to(np.asarray(rgb, float), (len(F), 3))
    return vis, np.clip(rgb * k[:, None] + 0.10 * np.clip(n @ l, 0, 1)[:, None] ** 8, 0, 1)


def draw(ax, cam, meshes, zf=None):
    """meshes: list of (V world (m), F, rgb per face or one rgb). Draws everything in one depth order."""
    P2, Z, C = [], [], []
    if zf is not None:
        s = 0.5; c = cam["c"]; Q = np.array([[c[0] - s, c[1] - s, zf], [c[0] + s, c[1] - s, zf], [c[0] + s, c[1] + s, zf], [c[0] - s, c[1] + s, zf]])
        q = (Q - cam["c"]) @ np.stack([cam["r"], cam["u"]], 1) * 1e3; ax.add_collection(PolyCollection([q], facecolors=["#ececec"], edgecolors="none", zorder=0))
    for V, F, rgb in meshes:
        vis, cols = shade(V, F, cam, rgb); Fv = F[vis]; q = (V - cam["c"]) @ np.stack([cam["r"], cam["u"]], 1) * 1e3
        P2.append(q[Fv]); Z.append(((V[Fv].mean(1) - cam["c"]) @ cam["d"])); C.append(cols[vis])
    P2, Z, C = np.concatenate(P2), np.concatenate(Z), np.concatenate(C); o = np.argsort(Z)
    ax.add_collection(PolyCollection(P2[o], facecolors=C[o], edgecolors=C[o], linewidths=0.15, zorder=1))
    h = cam["h"] * 1e3; ax.set_xlim(-h, h); ax.set_ylim(-h * cam.get("ylo", 0.62), h * cam.get("yhi", 0.62)); ax.set_aspect("equal"); ax.axis("off")


DIE = np.array([0.80, 0.78, 0.74]); ROD = np.array([0.33, 0.36, 0.40])


def poke_camera(p, cases=("truth",)):
    tips, axes = com[f"tips_{p}"], com[f"axes_{p}"]; k = int(np.argmax(D["truth"][f"F_{p}"])); a = axes[k] / np.linalg.norm(axes[k]); ah = a - a[2] * np.array([0, 0, 1.0])
    ah = ah / np.linalg.norm(ah) if np.linalg.norm(ah) > 0.2 else np.array([1.0, 0, 0]); s = np.cross([0, 0, 1.0], ah); el, ph = np.radians(24), np.radians(35)
    d = np.cos(el) * (np.cos(ph) * s + np.sin(ph) * ah) + np.sin(el) * np.array([0, 0, 1.0])
    pts = np.concatenate([D[c][f"xs_{p}"].reshape(-1, 3) for c in cases] + [tips, tips + 0.03 * axes / np.linalg.norm(axes, axis=1, keepdims=True)])
    return fit_camera(d, pts, pad=1.04, yfrac=0.9)


# ---------------------------------------------------------------- figure: forces
def fig_forces():
    fig, axs = plt.subplots(2, NP, figsize=(7.2, 4.0), sharey="row")
    for i, sc in enumerate("CA"):
        for p in range(NP):
            ax = axs[i, p]; t = fit_t(p); ax.plot(t, com[f"Fobs_{p}"], ".", ms=3, color="#b5b5b5", zorder=1, label="observations (truth + noise)")
            for c in ["truth", f"{sc}_start", f"{sc}_twostage", f"{sc}_joint_cold", f"{sc}_joint_warm"]:
                m = meth(c); ax.plot(t, D[c][f"F_{p}"], color=COL[m], ls=DASH[m], lw=1.6 if m in ("truth", "joint_warm") else 1.1, label=LAB[m], zorder=3 if m == "truth" else 2)
            ax.set_title(f"poke {p + 1} ({'held out' if p == 3 else 'fitted'})" if i == 0 else "", fontsize=9)
            if p == 0:
                ax.set_ylabel(f"{'C: true start shape' if sc == 'C' else 'A: vbd0 start shape'}\nrod force (N)")
            if i == 1:
                ax.set_xlabel("time in poke (s)")
            if p == 3:
                ax.set_facecolor("#f6f6f6")
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0)); fig.tight_layout()
    fig.savefig(f"{OUT}/fig_forces.png"); return fig


# ---------------------------------------------------------------- figure: shape errors on the true surface
def fig_shapes():
    rows = [("C_twostage", "C · point cloud / two-stage"), ("C_joint_warm", "C · joint, warm start"), ("A_start", "A · start shape (vbd0)"), ("A_twostage", "A · point cloud / two-stage"), ("A_joint_cold", "A · joint, cold start")]
    Xw = Xt @ R0.T + tp; views = [("from above", fit_camera(np.array([0.55, -0.65, 0.75]), Xw, pad=1.03)), ("from below", fit_camera(np.array([-0.5, 0.6, -0.75]), Xw, pad=1.03))]
    fig, axs = plt.subplots(len(rows), 3, figsize=(7.2, 11.4), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
    cm = plt.get_cmap("RdBu_r")
    for i, (cname, title) in enumerate(rows):
        lim = 0.2 if cname.startswith("C") else 1.5; norm = TwoSlopeNorm(0, -lim, lim); e = ERR[cname]; fe = e[tri].mean(1); rgb = cm(norm(fe))[:, :3]
        for j, (vn, cam) in enumerate(views):
            ax = axs[i, j]; draw(ax, cam, [(Xw, tri, rgb)])
            if j == 0:
                for cb in contact_body:
                    q = ((cb @ R0.T + tp) - cam["c"]) @ np.stack([cam["r"], cam["u"]], 1) * 1e3; ax.plot(q[0], q[1], "x", color="#111111", ms=6, mew=1.4, zorder=5)
            if i == 0:
                ax.set_title(vn, fontsize=9)
        ax = axs[i, 2]; ax.axis("off")
        ax.text(0, 0.82, title, fontsize=9, transform=ax.transAxes, va="top")
        ax.text(0, 0.58, f"rms {np.sqrt((e ** 2).mean()):.3f} mm\nnear pokes {np.sqrt((e[near] ** 2).mean()):.3f} mm\nmax {np.abs(e).max():.2f} mm", fontsize=8, transform=ax.transAxes, va="top", color="#444444")
        cax = ax.inset_axes([0.0, 0.08, 0.85, 0.07]); sm = plt.cm.ScalarMappable(norm=norm, cmap=cm); cb = fig.colorbar(sm, cax=cax, orientation="horizontal"); cb.set_ticks([-lim, 0, lim]); cb.ax.tick_params(labelsize=7)
        cb.set_label("fitted − true surface (mm)", fontsize=7)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.01, wspace=0.03, hspace=0.05); fig.savefig(f"{OUT}/fig_shapes.png"); return fig


# ---------------------------------------------------------------- figure: optimisation histories from the run logs
pat = re.compile(r"eval (\d+): log mu ([-\d.]+), nu ([-\d.]+); L ([\d.]+) \(force ([\d.]+), points ([\d.]+)(?:, reg ([\d.]+))?\), force rms ([\d.]+) N")


def parse(fn):
    sec, out = None, {"twostage": [], "joint": []}
    for line in open(fn, encoding="utf-8", errors="replace"):
        if "(1) two-stage" in line:
            sec = "twostage"
        elif "(2) joint" in line:
            sec = "joint"
        m = pat.search(line)
        if m and sec:
            out[sec].append([float(m.group(i)) for i in (2, 3, 4, 8)])
    return {k: np.array(v) for k, v in out.items()}


def fig_history():
    H = {sc: (parse(f"{VIZ}/run_{sc}.stdout"), parse(f"{VIZ}/run_{sc}_warm.stdout")) for sc in "CA"}
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.2), sharex="row")
    for i, sc in enumerate("CA"):
        cold, warm = H[sc]; n2 = len(cold["twostage"]); series = [("twostage", np.arange(1, n2 + 1), cold["twostage"]), ("joint_cold", np.arange(1, len(cold["joint"]) + 1), cold["joint"]),
                                                                    ("joint_warm", n2 + np.arange(1, len(warm["joint"]) + 1), warm["joint"])]
        for m, x, h in series:
            if len(h) == 0:
                continue
            kw = dict(color=COL[m], ls=DASH[m], lw=1.4, marker="o", ms=2.5, label=LAB[m])
            axs[i, 0].plot(x, h[:, 3], **kw); axs[i, 1].plot(x, 100 * (np.exp(h[:, 0]) / mu_t - 1), **kw); axs[i, 2].plot(x, h[:, 1], **kw)
        axs[i, 0].axhline(sigF, color="#6b6b6b", lw=0.8, ls=":"); axs[i, 0].text(1, sigF * 1.15, "noise level", fontsize=7, color="#6b6b6b"); axs[i, 0].set_yscale("log")
        axs[i, 0].set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10]); axs[i, 0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")); axs[i, 0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        lo_, hi_ = axs[i, 0].get_ylim(); axs[i, 0].set_ylim(min(lo_, 0.09), hi_)
        axs[i, 1].axhline(0, color="#6b6b6b", lw=0.8, ls=":"); axs[i, 2].axhline(nu_t, color="#6b6b6b", lw=0.8, ls=":")
        axs[i, 0].set_ylabel(f"{sc}\nforce rms, fitted pokes (N)"); axs[i, 1].set_ylabel("μ error (%)"); axs[i, 2].set_ylabel("Poisson ratio ν")
    for ax in axs[1]:
        ax.set_xlabel("evaluation (forward + adjoint)")
    axs[0, 0].set_title("force misfit"); axs[0, 1].set_title("shear modulus"); axs[0, 2].set_title("Poisson ratio (truth 0.1)")
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0)); fig.tight_layout(); fig.savefig(f"{OUT}/fig_history.png"); return fig


# ---------------------------------------------------------------- figure: the die slides and tilts under the rod (truth)
def fig_sliding():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for p in range(NP):
        xs = D["truth"][f"xs_{p}"].astype(float); t = fit_t(p); c0 = xs[0].mean(0); dr = np.linalg.norm(xs.mean(1)[:, :2] - c0[:2], axis=1) * 1e3
        rot = []
        for x in xs:
            A, B = xs[0] - xs[0].mean(0), x - x.mean(0); U, _, Vt = np.linalg.svd(A.T @ B); d = np.sign(np.linalg.det(U @ Vt)); R = (U @ np.diag([1, 1, d]) @ Vt).T
            rot.append(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
        col = plt.get_cmap("Greys")(0.45 + 0.15 * p); axs[0].plot(t, D["truth"][f"F_{p}"], color=col, lw=1.3, label=f"poke {p + 1}"); axs[1].plot(t, dr, color=col, lw=1.3); axs[2].plot(t, rot, color=col, lw=1.3)
    axs[0].set_ylabel("rod force (N)"); axs[1].set_ylabel("sideways drift of the die (mm)"); axs[2].set_ylabel("rotation of the die (deg)")
    for ax in axs:
        ax.set_xlabel("time in poke (s)")
    axs[0].legend(loc="upper right"); fig.suptitle("Truth model driven by the rod trajectories of take 1", x=0.01, ha="left", fontsize=9); fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(f"{OUT}/fig_sliding.png"); return fig


# ---------------------------------------------------------------- figure: the rod passes through the die mesh in the simulation
def fig_puncture():
    from matplotlib.patches import Patch
    fig, axs = plt.subplots(2, NP, figsize=(7.2, 4.0), sharey="row", sharex="col"); out = []
    for p in range(NP):
        t = fit_t(p); Fr = np.asarray(com[f"Freal_{p}"], float); Fs = D["truth"][f"F_{p}"].astype(float); top0 = D["truth"][f"xs_{p}"][0][:, 2].max()
        dep = (top0 - com[f"tips_{p}"][:, 2]) * 1e3; k = int(np.argmax(Fs)); kr = int(np.argmax(Fr))
        ins = (dep > 5) & (Fs < 0.5) & (np.arange(len(t)) > k)
        axs[0, p].plot(t, Fr, color="#111111", lw=1.5, label="measured force (PokeFlex, take 1)"); axs[0, p].plot(t, Fs, color="#ff4a1c", lw=1.5, label="simulated force, truth model")
        axs[1, p].plot(t, dep, color="#555555", lw=1.4); axs[1, p].axhline(0, color="#999999", lw=0.8, ls=":")
        for a in axs[:, p]:
            for i in np.flatnonzero(ins):
                a.axvspan(t[i] - 0.5 / fps, t[i] + 0.5 / fps, color="#ffd9cc", lw=0, zorder=0)
        axs[0, p].set_title(f"poke {p + 1}{' (held out)' if p == 3 else ''}", fontsize=9); axs[1, p].set_xlabel("time in poke (s)")
        kz = np.flatnonzero(ins); out.append(dict(poke=p + 1, sim_peak=float(Fs.max()), sim_peak_depth=float(dep[k]), sim_zero_depth=float(dep[kz[0]]) if len(kz) else None,
                                                   real_peak=float(Fr.max()), real_peak_depth=float(dep[kr]), deepest=float(dep.max()), frames_inside=int(len(kz)), frames=int(len(t))))
        log(f"puncture poke {p + 1}: sim peak {Fs.max():.1f} N at depth {dep[k]:.0f} mm; sim force ~0 from depth {dep[kz[0]] if len(kz) else float('nan'):.0f} mm for {len(kz)} of {len(t)} frames; "
            f"measured peak {Fr.max():.1f} N at depth {dep[kr]:.0f} mm; deepest {dep.max():.0f} mm")
    axs[0, 0].set_ylabel("rod force (N)"); axs[1, 0].set_ylabel("rod tip below the die's\nstarting top (mm)")
    h, l = axs[0, 0].get_legend_handles_labels(); h.append(Patch(color="#ffd9cc")); l.append("rod below the surface, simulated force 0")
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.995), fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/fig_puncture.png")
    json.dump(out, open(f"{OUT}/puncture.json", "w"), indent=1); return fig


# ---------------------------------------------------------------- figure: force misfit scan (scenario C, truth shape)
def fig_scan():
    rows = [tuple(map(float, m.groups())) for m in re.finditer(r"mu x([\d.]+) nu ([\d.]+): force misfit L\s+([\d.]+), rms ([\d.]+) N", open(f"{VIZ}/scan_C.log").read())]
    if not rows:
        return None
    R = np.array(rows); fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
    s = R[np.isclose(R[:, 1], 0.25)]; s = s[np.argsort(s[:, 0])]; axs[0].plot(s[:, 0], s[:, 3], "o-", color="#111111", ms=3.5, lw=1.2); axs[0].set_xlabel("μ / μ true  (ν = 0.25)"); axs[0].set_ylabel("force rms (N)")
    for mf, col in ((1.0, "#111111"), (1.2257, "#2f6db5")):
        s = R[np.isclose(R[:, 0], mf)]; s = s[np.argsort(s[:, 1])]; axs[1].plot(s[:, 1], s[:, 3], "o-", color=col, ms=3.5, lw=1.2, label=f"μ × {mf:g}")
    axs[1].set_xlabel("Poisson ratio ν"); axs[1].legend(loc="upper left"); axs[0].set_title("along μ"); axs[1].set_title("along ν")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_scan.png"); return fig


# ---------------------------------------------------------------- videos: die + rod, truth beside two fits, force trace with cursor
def video(sc, cases, fn, hold=6, vfps=10):
    import imageio.v2 as iio
    titles = {c: f"{LAB[meth(c)]}\n{mat_str(c)}" for c in cases}; cams = [poke_camera(p, cases) for p in range(NP)]
    tl = []; off = 0.0
    for p in range(NP):
        tl.append(off + fit_t(p)); off = tl[-1][-1] + 0.25
    W = iio.get_writer(fn, fps=vfps, codec="libx264", quality=7, macro_block_size=16, ffmpeg_log_level="error")
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100); gs = fig.add_gridspec(2, len(cases), height_ratios=[3.0, 1.15], hspace=0.12, wspace=0.0, left=0.05, right=0.99, top=0.86, bottom=0.08)
    a3 = [fig.add_subplot(gs[0, j]) for j in range(len(cases))]; af = fig.add_subplot(gs[1, :])
    for p in range(NP):
        af.plot(tl[p], com[f"Fobs_{p}"], ".", ms=4, color="#b5b5b5", zorder=1, label="observations" if p == 0 else None)
        for c in cases:
            m = meth(c); af.plot(tl[p], D[c][f"F_{p}"], color=COL[m], ls=DASH[m], lw=1.8 if m == "truth" else 1.4, label=LAB[m] if p == 0 else None)
        af.axvspan(tl[p][0] - 0.05, tl[p][-1] + 0.05, color="#f3f3f3" if p == 3 else "none", zorder=0); af.text(tl[p][0], 1.02, f"poke {p + 1}{' (held out)' if p == 3 else ''}", transform=af.get_xaxis_transform(), fontsize=10)
    af.set_xlabel("time (s)", fontsize=11); af.set_ylabel("rod force (N)", fontsize=11); af.legend(loc="upper left", ncol=len(cases) + 1, fontsize=10, bbox_to_anchor=(0, 1.32)); af.tick_params(labelsize=10)
    cur = af.axvline(0, color="#ff4a1c", lw=1.2); sup = fig.suptitle("", x=0.05, y=0.975, ha="left", fontsize=13)
    frames = [(p, k) for p in range(NP) for k in list(range(nfr[p])) + [nfr[p] - 1] * hold]
    for n, (p, k) in enumerate(frames):
        tip, axv = com[f"tips_{p}"][k], com[f"axes_{p}"][k]; RV, RF = rod_mesh(tip, axv, float(com["rad"]), float(com["re"]))
        for j, c in enumerate(cases):
            ax = a3[j]; ax.clear(); X = D[c][f"xs_{p}"][k].astype(float); draw(ax, cams[p], [(X, tri, DIE), (RV, RF, ROD)], zf=float(com["zf"]))
            ax.set_title(titles[c], fontsize=11, loc="left", color=COL[meth(c)] if meth(c) != "truth" else "#111111")
            ax.text(0.02, 0.03, f"rod force {np.round(D[c][f'F_{p}'][k], 1) + 0.0:5.1f} N", transform=ax.transAxes, fontsize=11, color="#333333")
        cur.set_xdata([tl[p][k]] * 2); sup.set_text(f"Scenario {sc} · poke {p + 1} of 4 · frame {k} · t = {k / fps:.2f} s   (simulated, synthetic truth)")
        fig.canvas.draw(); W.append_data(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
        if n % 40 == 0:
            log(f"video {sc}: frame {n + 1} of {len(frames)}")
    W.close(); plt.close(fig)


# ---------------------------------------------------------------- 3D viewer data (quantised positions, per-node shape error, forces, rod)
def viewer(cases):
    allp = np.concatenate([D[c][f"xs_{p}"].reshape(-1, 3) for c in cases for p in range(NP)]); lo = allp.min(0) - 1e-3; step = 1e-5
    vd = dict(tri=base64.b64encode(tri.astype(np.uint16).tobytes()).decode(), ns=int(len(Xt)), lo=lo.tolist(), step=step, frames=[int(n) for n in nfr], fps=fps,
              rad=float(com["rad"]), re=float(com["re"]), zf=float(com["zf"]), cases=[], tips=[], axes=[], fobs=[com[f"Fobs_{p}"].tolist() for p in range(NP)])
    for p in range(NP):
        vd["tips"].append(np.round(com[f"tips_{p}"], 6).tolist()); vd["axes"].append(np.round(com[f"axes_{p}"], 6).tolist())
    for c in cases:
        q = np.concatenate([np.round((D[c][f"xs_{p}"].reshape(-1, 3) - lo) / step) for p in range(NP)]); assert q.max() < 65535
        vd["cases"].append(dict(id=c, label=("truth" if c == "truth" else f"{c[0]} · {LAB[meth(c)]}"), mat=mat_str(c), pos=base64.b64encode(q.astype(np.uint16).tobytes()).decode(),
                                err=np.round(ERR[c], 4).tolist(), F=[np.round(D[c][f"F_{p}"], 3).tolist() for p in range(NP)]))
    with open(f"{OUT}/viewer_data.js", "w") as f:
        f.write("window.VD=" + json.dumps(vd, separators=(",", ":")) + ";\n")
    log(f"viewer data {os.path.getsize(f'{OUT}/viewer_data.js') / 1e6:.1f} MB")


summary = {c: dict(err_rms=float(np.sqrt((ERR[c] ** 2).mean())), err_near=float(np.sqrt((ERR[c][near] ** 2).mean())), err_max=float(np.abs(ERR[c]).max()), mat=mat_str(c),
                   theta=D[c]["theta"].tolist(), peaks=[float(D[c][f"F_{p}"].max()) for p in range(NP)]) for c in CASES}
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
STEPS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["figs", "viewer", "videos"]
if "figs" in STEPS:
    for fn in (fig_forces, fig_shapes, fig_history, fig_sliding, fig_scan, fig_puncture):
        f = fn(); plt.close("all"); log(f"{fn.__name__} done")
if "puncture" in STEPS:
    fig_puncture(); plt.close("all"); log("fig_puncture done")
if "viewer" in STEPS:
    viewer(["truth", "C_joint_warm", "A_start", "A_twostage", "A_joint_cold"])
if "videos" in STEPS:
    video("C", ["truth", "C_twostage", "C_joint_warm"], f"{OUT}/video_C.mp4"); log("video C done")
    video("A", ["truth", "A_twostage", "A_joint_cold"], f"{OUT}/video_A.mp4"); log("video A done")
log("all done")
