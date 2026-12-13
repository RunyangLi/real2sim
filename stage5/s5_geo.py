"""Stage 5, 5B: superelliptic edge of the dice from the stage 4 fused point cloud (CPU). Products: ~/r2s_pokeflex/stage5/out/geo5.json
    python s5_geo.py diag      face heights vs in-face position, edge-band fits and an (r, p) grid of the residual, on the g4 and geo5 poses
    python s5_geo.py fit       edge rounding size r (up to the shortest half length; RMAX_MM overrides) and exponent p with the three lengths fixed at g4 (156.07 / 154.87 / 157.58 mm); the rest and
                               flight frames of 4A.3 (same frames, same axis assignment), poses refitted with the new shape, alternating with
                               the shape fit until r changes < 0.01 mm and p < 0.002; delete-one-group jackknife (groups T1..T8, D1..D3, poses
                               held) for the standard errors; pose change against g4 per frame; edge profile against the new edge
Shape: q in the body frame, a = |q| - (h - r), m = max(a, 0); f = ||m||_p + min(max_k a_k, 0) - r (p = 2: the g4 rounded box). Residuals and
pose fits use f / |grad f| (the first-order distance; = f on the faces and for p = 2), soft L1 with a 2 mm scale, as 4A.3.
T6 and T7 frames are not used (development takes only, as 4A.3).
"""
import os, sys, json, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
HOME = os.path.expanduser("~/r2s_pokeflex"); S5 = HOME + "/stage5"; OUT = S5 + "/out"; OUT4 = HOME + "/stage4/out"; PH = HOME + "/phys"
sys.path[:0] = [PH]
import drop_data as DD
MODE = sys.argv[1] if len(sys.argv) > 1 else "none"


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


def sdfn(q, h, r, p):
    """First-order signed distance to the superelliptic rounded box (f / |grad f|, see the module notes)."""
    a = np.abs(q) - (h - r); m = np.maximum(a, 0.0); n = (m ** p).sum(1) ** (1.0 / p); f = n + np.minimum(a.max(1), 0.0) - r
    g = np.ones(len(q)); k = n > 0
    g[k] = np.sqrt((m[k] ** (2 * (p - 1))).sum(1)) / n[k] ** (p - 1)
    return f / np.maximum(g, 1e-12)


def pose_res(x, pts, R0, h, r, p):
    R = R0 @ Rot.from_rotvec(x[:3]).as_matrix(); return sdfn((pts - x[3:6]) @ R, h, r, p)


def fit_pose(pts, R0, t0, h, r, p):
    s = least_squares(pose_res, np.r_[0.0, 0.0, 0.0, t0], args=(pts, R0, h, r, p), loss="soft_l1", f_scale=0.002)
    R = R0 @ Rot.from_rotvec(s.x[:3]).as_matrix(); d = pose_res(s.x, pts, R0, h, r, p); return R, s.x[3:6], d


def ang(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def load_frames(G, rng):
    clouds = {}; frames = []
    for key, P_ in G["poses"].items():
        src = key.split("f")[0]; f = int(key.split("f")[1])
        if src.startswith("T"):
            n = int(src[1:])
            if n not in clouds:
                clouds[n] = np.load(f"{PH}/takes/FoamDice_T{n}_frames.npz")["pts"]
            P = np.asarray(clouds[n][f], float)
        else:
            if "drops" not in clouds:
                clouds["drops"] = DD.load_drops(f"{PH}/takes/FoamDice_drops.npz")
            P = np.asarray(clouds["drops"][int(src[1:]) - 1]["pts"][f], float)
        P = P[np.isfinite(P).all(1)]
        frames.append(dict(key=key, grp=src, src="rest" if src.startswith("T") else "flight", P=P, sub=P[rng.choice(len(P), min(1200, len(P)), replace=False)],
                           R=np.asarray(P_["R"], float), t=np.asarray(P_["t"], float), perm=tuple(P_["perm"])))
    return frames


if MODE == "diag":
    # face shape and edge-band fits, on the 4A.3 (g4) poses and on the poses of geo5.json
    G4 = json.load(open(f"{OUT4}/geo4a3.json")); G5 = json.load(open(f"{OUT}/geo5.json")); h = 0.5e-3 * np.asarray(G4["L_mm"], float); r4 = 1e-3 * float(G4["r_mm"])
    out = {}
    for lab, G in (("poses_g4", G4), ("poses_g5", G5)):
        fr = load_frames(G, np.random.default_rng(0)); Q = np.concatenate([np.abs(((F["P"] - F["t"]) @ F["R"])[:, list(F["perm"])]) for F in fr]); o = {}
        a = Q - (h - r4)
        for c in range(3):                                                                                    # face c: height above the g4 face plane vs in-face position
            o1, o2 = [k for k in range(3) if k != c]; dpos = np.maximum(Q[:, o1] / h[o1], Q[:, o2] / h[o2]); m = (Q[:, c] > h[c] - 0.012) & (a[:, o1] < 0) & (a[:, o2] < 0)
            rows = []
            for lo_, hi_ in zip(np.arange(0, 0.6, 0.1), np.arange(0.1, 0.7, 0.1)):
                s_ = m & (dpos >= lo_) & (dpos < hi_)
                rows.append(dict(pos=[round(lo_, 1), round(hi_, 1)], n=int(s_.sum()), dz_median_mm=float(1e3 * np.median(Q[s_, c] - h[c])) if s_.sum() > 50 else None))
            o[f"face_{c}"] = rows
        band = (a > -0.005).sum(1) >= 2; o["n_band"] = int(band.sum()); o["n_all"] = len(Q); Qb = Q[band]
        for nm, x0, lb, ub, fixr in (("band_rp", [r4, 2.0], [0.004, 1.2], [h.min() - 1e-4, 8.0], None), ("band_p_r4", [2.0], [1.2], [8.0], r4)):
            if fixr is None:
                res = lambda x: sdfn(Qb, h, x[0], x[1])
            else:
                res = lambda x: sdfn(Qb, h, fixr, x[0])
            s_ = least_squares(res, x0, loss="soft_l1", f_scale=0.002, bounds=(lb, ub)); e = res(s_.x)
            o[nm] = dict(x=s_.x.tolist(), rms_mm=float(1e3 * np.sqrt(np.mean(e ** 2))), rms_g4_mm=float(1e3 * np.sqrt(np.mean(sdfn(Qb, h, r4, 2.0) ** 2))))
        Qs = np.concatenate([np.abs(((F["sub"] - F["t"]) @ F["R"])[:, list(F["perm"])]) for F in fr]); res = lambda x: sdfn(Qs, h, x[0], x[1])
        s_ = least_squares(res, [0.05, 3.0], loss="soft_l1", f_scale=0.002, bounds=([0.004, 1.2], [h.min() - 1e-4, 8.0])); o["all_rp_wide"] = dict(x=s_.x.tolist(), rms_mm=float(1e3 * np.sqrt(np.mean(res(s_.x) ** 2))))
        prof = []                                                                                           # rms of the all-point fit on a grid of (r, p)
        for rr in (0.0325, 0.04, 0.05, 0.06, 0.07, 0.077):
            for pp in (2.0, 2.6, 3.5, 5.0):
                e = sdfn(Qs, h, rr, pp); prof.append(dict(r_mm=1e3 * rr, p=pp, rms_clip_mm=float(1e3 * np.sqrt(np.mean(np.minimum(e ** 2, 0.01 ** 2)))), med_abs_mm=float(1e3 * np.median(np.abs(e)))))
        o["grid"] = prof; out[lab] = o
        print(lab, {k: v for k, v in o.items() if k in ("band_rp", "band_p_r4", "all_rp_wide", "n_band", "n_all")}, flush=True)
        for c in range(3):
            print("  face", c, [(r_["pos"], r_["dz_median_mm"] if r_["dz_median_mm"] is None else round(r_["dz_median_mm"], 2)) for r_ in o[f"face_{c}"]])
        print("  grid", [(g["r_mm"], g["p"], round(g["rms_clip_mm"], 3)) for g in prof])
    jdump(out, f"{OUT}/geo5_diag.json")

if MODE == "fit":
    G = json.load(open(f"{OUT4}/geo4a3.json")); h = 0.5e-3 * np.asarray(G["L_mm"], float); r4 = 1e-3 * float(G["r_mm"]); rng = np.random.default_rng(0)
    RMAX = float(os.environ.get("RMAX_MM", 1e3 * (h.min() - 5e-5))) / 1e3                               # rounding size up to the shortest half length (first run: 70 mm)
    clouds = {}
    frames = []
    for key, P_ in G["poses"].items():
        src = key.split("f")[0]; f = int(key.split("f")[1])
        if src.startswith("T"):
            n = int(src[1:])
            if n not in clouds:
                clouds[n] = np.load(f"{PH}/takes/FoamDice_T{n}_frames.npz")["pts"]
            P = np.asarray(clouds[n][f], float)
        else:
            if "drops" not in clouds:
                clouds["drops"] = DD.load_drops(f"{PH}/takes/FoamDice_drops.npz")
            P = np.asarray(clouds["drops"][int(src[1:]) - 1]["pts"][f], float)
        P = P[np.isfinite(P).all(1)]
        frames.append(dict(key=key, grp=src, src="rest" if src.startswith("T") else "flight", P=P, sub=P[rng.choice(len(P), min(1200, len(P)), replace=False)],
                           R4=np.asarray(P_["R"], float), t4=np.asarray(P_["t"], float), R=np.asarray(P_["R"], float), t=np.asarray(P_["t"], float), perm=tuple(P_["perm"])))
    print("frames", len(frames), flush=True)

    def hp(F):
        return h[np.argsort(F["perm"])]

    def Qall(Fs):
        return np.concatenate([np.abs(((F["sub"] - F["t"]) @ F["R"])[:, list(F["perm"])]) for F in Fs])

    def shape_fit(Fs, x0):
        Q = Qall(Fs); res = lambda x: sdfn(Q, h, x[0], x[1])
        s = least_squares(res, x0, loss="soft_l1", f_scale=0.002, bounds=([0.004, 1.2], [RMAX, 8.0])); e = res(s.x)
        cov = np.linalg.inv(s.jac.T @ s.jac) * np.mean(e ** 2)
        return s.x.copy(), np.sqrt(np.diag(cov)), float(np.sqrt(np.mean(e ** 2))), float(np.sqrt(np.mean(np.minimum(e ** 2, 0.01 ** 2))))

    # g4 reference: the 4A.3 poses and the circular edge, residuals with the same estimator
    Q4 = Qall(frames); e4 = sdfn(Q4, h, r4, 2.0); res = dict(L_mm=(2e3 * h).tolist(), g4=dict(r_mm=1e3 * r4, p=2.0, rms_mm=float(1e3 * np.sqrt(np.mean(e4 ** 2))),
                                                                                       rms_clip_mm=float(1e3 * np.sqrt(np.mean(np.minimum(e4 ** 2, 0.01 ** 2))))))
    x = np.array([r4, 2.0]); hist = []; res["r_upper_bound_mm"] = 1e3 * RMAX
    for it in range(12):
        for F in frames:
            F["R"], F["t"], d = fit_pose(F["sub"], F["R"], F["t"], hp(F), x[0], x[1]); F["e"] = float(np.sqrt(np.mean(np.minimum(d ** 2, 0.01 ** 2))))
        xn, se, rms, rmsc = shape_fit(frames, x); ch = (1e3 * abs(xn[0] - x[0]), abs(xn[1] - x[1])); x = xn
        hist.append(dict(it=it, r_mm=1e3 * x[0], p=x[1], d_r_mm=ch[0], d_p=ch[1], rms_mm=1e3 * rms, rms_clip_mm=1e3 * rmsc)); print(hist[-1], flush=True)
        if ch[0] < 0.01 and ch[1] < 0.002:
            break
    res.update(iterations=hist, r_mm=1e3 * x[0], p=float(x[1]), se_fit=dict(r_mm=1e3 * se[0], p=float(se[1])), rms_mm=hist[-1]["rms_mm"], rms_clip_mm=hist[-1]["rms_clip_mm"])
    # rest-only / flight-only and delete-one-group jackknife (poses held)
    for src in ("rest", "flight"):
        xs, _, rm, _ = shape_fit([F for F in frames if F["src"] == src], x); res[f"only_{src}"] = dict(r_mm=1e3 * xs[0], p=float(xs[1]), rms_mm=1e3 * rm)
    groups = sorted({F["grp"] for F in frames}); loo = np.array([shape_fit([F for F in frames if F["grp"] != g], x)[0] for g in groups]); nG = len(groups)
    jse = np.sqrt((nG - 1) / nG * ((loo - loo.mean(0)) ** 2).sum(0))
    res["jackknife"] = dict(groups=groups, se_r_mm=float(1e3 * jse[0]), se_p=float(jse[1]), loo=[dict(group=g, r_mm=1e3 * a[0], p=float(a[1])) for g, a in zip(groups, loo)])
    # edge profile against the fitted edge (straight edge segments, angle from the face), as 4A.3
    Q = np.concatenate([np.abs(((F["P"] - F["t"]) @ F["R"])[:, list(F["perm"])]) for F in frames]); prof = {}; r5, p5 = x
    for c in range(3):
        a_, b_ = [k for k in range(3) if k != c]; u = Q[:, a_] - (h[a_] - r4); w = Q[:, b_] - (h[b_] - r4); m = (u > 0) & (w > 0) & (Q[:, c] < h[c] - r4 - 0.005)   # g4 edge strips
        th = np.degrees(np.arctan2(w[m], u[m])); dd = sdfn(Q[m], h, r5, p5); dd4 = sdfn(Q[m], h, r4, 2.0); rows = []
        for lo_, hi_ in zip(range(0, 90, 10), range(10, 100, 10)):
            s_ = (th >= lo_) & (th < hi_)
            rows.append(dict(theta=[lo_, hi_], n=int(s_.sum()), dev_g5_median_mm=float(1e3 * np.median(dd[s_])) if s_.sum() > 20 else None,
                             dev_g4_median_mm=float(1e3 * np.median(dd4[s_])) if s_.sum() > 20 else None))
        prof[f"edge_along_{c}"] = rows
    res["edge_profile"] = prof
    for lab in ("g5", "g4"):
        v = [x_[f"dev_{lab}_median_mm"] for rr in prof.values() for x_ in rr if x_[f"dev_{lab}_median_mm"] is not None]; res[f"edge_max_abs_dev_{lab}_mm"] = float(np.max(np.abs(v))) if v else None
    # 45 degree bulge of the superellipse over the circle, and the pose change per frame
    res["bulge45_mm"] = float(1e3 * (r4 * (np.sqrt(2) - 1) - np.sqrt(2) * r5 * (1 - 2 ** (-1 / p5))))                # outward shift of the 45 degree point vs g4
    pc = {}
    for F in frames:
        pc[F["key"]] = dict(deg=ang(F["R4"], F["R"]), mm=float(1e3 * np.linalg.norm(F["t"] - F["t4"])), e_mm=1e3 * F["e"])
    res["pose_change"] = pc
    summ = {}
    for g in groups:
        ks = [k for k in pc if k.split("f")[0] == g]; dg = np.array([pc[k]["deg"] for k in ks]); mm = np.array([pc[k]["mm"] for k in ks])
        summ[g] = dict(n=len(ks), deg_median=float(np.median(dg)), deg_max=float(dg.max()), mm_median=float(np.median(mm)), mm_max=float(mm.max()))
    res["pose_change_by_group"] = summ
    res["poses"] = {F["key"]: dict(R=F["R"], t=F["t"], perm=F["perm"], e_mm=1e3 * F["e"]) for F in frames}
    jdump(res, f"{OUT}/geo5.json")
    print("r %.2f mm (se fit %.2f, jk %.2f)  p %.3f (se fit %.3f, jk %.3f) | rms g4 %.3f -> g5 %.3f mm | edge max dev g4 %s g5 %s mm" % (
        res["r_mm"], res["se_fit"]["r_mm"], res["jackknife"]["se_r_mm"], res["p"], res["se_fit"]["p"], res["jackknife"]["se_p"], res["g4"]["rms_mm"], res["rms_mm"],
        res["edge_max_abs_dev_g4_mm"], res["edge_max_abs_dev_g5_mm"]))
    print({g: (round(v["deg_median"], 2), round(v["deg_max"], 2)) for g, v in summ.items()})
