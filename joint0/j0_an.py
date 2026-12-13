"""joint0 analysis (CPU) -> out/an_j0.json. Definitions are those of docs/joint0_rules.md."""
import os, sys, json, numpy as np
HOME = os.path.expanduser("~/r2s_pokeflex"); OUT = HOME + "/joint0/out"; S5OUT = HOME + "/stage5/out"
SIG_F, SIG_S, NOBS = 1.0, 0.0025, 3000.0


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


def L(tag):
    return dict(np.load(f"{OUT}/tk_{tag}.npz", allow_pickle=False))


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def fz(Z, i=0):
    return Z["F"][i, :, 2]


def onset(Z, i, j, thr=1.0):
    """Tip height (m) at which F_z first exceeds thr in poke j (linear interpolation between frames)."""
    i0, i1 = Z["runs"][j] - Z["f0"]; f = fz(Z, i)[i0:i1 + 1]; z = Z["tips"][i0:i1 + 1, 2]; k = np.where(f > thr)[0]
    if not len(k):
        return None
    k = int(k[0])
    if k == 0:
        return float(z[0])
    a = (thr - f[k - 1]) / (f[k] - f[k - 1]); return float(z[k - 1] + a * (z[k] - z[k - 1]))


def dent(Z, i, j):
    """Surface displacement field of poke j: positions at the deepest-tip frame minus those at the frame before the poke; nodes within 60 mm (horizontal) of the tip."""
    keep = list(Z["keep"]); kd = int(Z["kd"][j]); kb = max(int(Z["w0"]), int(Z["runs"][j][0] - Z["f0"] - 1)); Xd = Z["Xs"][i][keep.index(kd)].astype(float); Xb = Z["Xs"][i][keep.index(kb)].astype(float)
    near = np.linalg.norm(Xb[:, :2] - Z["tips"][kd][:2], axis=1) < 0.060; return Xd - Xb, near


def compare(A, ia, B, ib):
    """Run (A, ia) against the reference (B, ib): force over the window, per poke peak / loading / unloading / onset / dent, surface nodes."""
    w0, w1 = int(B["w0"]), int(B["w1"]); fa, fb = fz(A, ia), fz(B, ib); o = dict(force_rms_N=rms(fa[w0:w1 + 1] - fb[w0:w1 + 1]), force_maxabs_N=float(np.abs(fa[w0:w1 + 1] - fb[w0:w1 + 1]).max()), pokes=[])
    for j, (i0, i1) in enumerate(B["runs"] - B["f0"]):
        kp = i0 + int(np.argmax(fb[i0:i1 + 1])); da, na = dent(A, ia, j); db, nb = dent(B, ib, j); oa, ob = onset(A, ia, j), onset(B, ib, j)
        o["pokes"].append(dict(poke=int(B["pnum"][j]), peak_ref_N=float(fb[i0:i1 + 1].max()), peak_N=float(fa[i0:i1 + 1].max()), dpeak_N=float(fa[i0:i1 + 1].max() - fb[i0:i1 + 1].max()),
                               dpeak_rel=float(fa[i0:i1 + 1].max() / fb[i0:i1 + 1].max() - 1), load_rms_N=rms(fa[i0:kp + 1] - fb[i0:kp + 1]), unload_rms_N=rms(fa[kp + 1:i1 + 1] - fb[kp + 1:i1 + 1]) if i1 > kp else 0.0,
                               onset_shift_mm=None if oa is None or ob is None else 1e3 * (oa - ob), dent_rms_mm=1e3 * float(np.sqrt(((da - db)[nb] ** 2).sum(1).mean())),
                               dent_max_mm=1e3 * float(np.linalg.norm((da - db)[nb], axis=1).max())))
    d = A["Xs"][ia].astype(float) - B["Xs"][ib].astype(float); o["surf_rms_mm"] = 1e3 * float(np.sqrt((d ** 2).sum(-1).mean())); o["surf_max_mm"] = 1e3 * float(np.linalg.norm(d, axis=-1).max())
    o["dpeak_max_abs_N"] = float(max(abs(p["dpeak_N"]) for p in o["pokes"])); return o


def normals(X, tri, surf):
    """Area-weighted vertex normals of the surface nodes (X: positions of the surface nodes in the order of surf)."""
    loc = -np.ones(surf.max() + 1, int); loc[surf] = np.arange(len(surf)); t = loc[tri]; n = np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]); N = np.zeros_like(X)
    for a in range(3):
        np.add.at(N, t[:, a], n)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)


def drop_state(fn):
    """Simplified post-bounce state (joint0 definition): frames after the first contact episode ends; v_h from a line fit of c_xy, v_z from a parabola fit of c_z
    evaluated at the first free frame, |w| mean rotation rate between consecutive frames, over 8 frames at 60 fps."""
    Z = np.load(fn); rc = Z["rec"]; sub = int(Z["sub"]); lo = int(Z["rec_lo"]); on = np.where(rc[:, 12] > 0)[0]
    gaps = np.where(np.diff(on) > sub)[0]; end = on[gaps[0]] if len(gaps) else on[-1]; k0 = (lo + int(end)) // sub + 2; k1 = min(k0 + 8, len(Z["c"])); t = np.arange(k1 - k0) / 60.0; c = Z["c"][k0:k1]
    vh = [np.polyfit(t, c[:, a], 1)[0] for a in (0, 1)]; pz = np.polyfit(t, c[:, 2], 2); Rm = Z["R"][k0:k1]
    w = [np.arccos(np.clip((np.trace(Rm[i + 1] @ Rm[i].T) - 1) / 2, -1, 1)) * 60.0 for i in range(len(Rm) - 1)]
    return dict(vz=float(pz[1]), vh=float(np.hypot(*vh)), w=float(np.mean(w)), k0=int(k0), frames=int(k1 - k0), contact_end_s=float((lo + int(end)) / sub / 60.0), jmin=float(Z["jrun"].min()), wall=float(Z["wall"]))


res = {}; have = lambda t: os.path.exists(f"{OUT}/tk_{t}.npz"); hd = lambda t: os.path.exists(f"{OUT}/dr_j0_{t}.npz")
if have("c1a") and have("c1b"):
    A, B = L("c1a"), L("c1b"); c = compare(B, 0, A, 0); res["C1_take"] = dict(c, identical=bool(np.array_equal(A["F"], B["F"]) and np.array_equal(A["Xs"], B["Xs"])), frames=int(A["n_run"]), pokes_n=len(A["runs"]),
                                                                         wall=[float(A["wall"]), float(B["wall"])], sub=int(A["sub"]), dt=float(A["dt"]), madd=float(A["madd"][0]))
    NF = max(c["force_rms_N"], 0.0); res["noise_floor"] = dict(force_rms_N=NF, peak_N=c["dpeak_max_abs_N"], surf_rms_mm=c["surf_rms_mm"], fallback_abs_N=0.02)
    try:
        Z = np.load(f"{S5OUT}/tk_b5L9_T1.npz", allow_pickle=True); F5 = np.asarray(Z["F"]); F5 = F5[0] if F5.ndim == 3 else F5; n = min(len(F5), A["F"].shape[1]); w0, w1 = int(A["w0"]), min(int(A["w1"]), n - 1)
        res["C3_vs_stage5_archive"] = dict(keys=list(Z.files)[:40], F_shape=list(np.asarray(Z["F"]).shape), force_rms_N=rms(F5[w0:w1 + 1, 2] - A["F"][0, w0:w1 + 1, 2]),
                                           force_maxabs_N=float(np.abs(F5[w0:w1 + 1, 2] - A["F"][0, w0:w1 + 1, 2]).max()), peak_archive=float(F5[w0:w1 + 1, 2].max()), peak_j0=float(A["F"][0, w0:w1 + 1, 2].max()))
    except Exception as ex:
        res["C3_vs_stage5_archive"] = dict(error=repr(ex))
if hd("c1a") and hd("c1b"):
    a, b = drop_state(f"{OUT}/dr_j0_c1a.npz"), drop_state(f"{OUT}/dr_j0_c1b.npz"); res["C1_drop"] = dict(a=a, b=b, d_vz=b["vz"] - a["vz"], d_vh=b["vh"] - a["vh"], d_w=b["w"] - a["w"])
    try:
        Z5 = np.load(f"{S5OUT}/dr_d51a_g40_cap8.npz"); Zj = np.load(f"{OUT}/dr_j0_c1a.npz"); n = min(len(Z5["c"]), len(Zj["c"]))
        res["C1_drop"]["vs_stage5_archive"] = dict(c_maxdiff_mm=1e3 * float(np.abs(Z5["c"][:n] - Zj["c"][:n]).max()))
    except Exception as ex:
        res["C1_drop"]["vs_stage5_archive"] = dict(error=repr(ex))
if have("c2_batch") and have("c1a") and have("c2_z1"):
    Bt, A, Z1 = L("c2_batch"), L("c1a"), L("c2_z1")
    res["C2"] = dict(inst0_vs_single_truth=compare(Bt, 0, A, 0), inst1_vs_single_z1=compare(Bt, 1, Z1, 0), vol_L=(1e3 * Bt["vol"]).tolist(), m_raw_kg=Bt["m_raw"].tolist(), wall=float(Bt["wall"]),
                     X0_minz_mm=[1e3 * float(Bt["X0"][i][:, 2].min()) for i in range(2)], z1_vs_truth=compare(Z1, 0, A, 0))
if have("c5_z1_noreseat") and have("c2_z1") and have("c1a"):
    N, Z1, A = L("c5_z1_noreseat"), L("c2_z1"), L("c1a")
    res["C5"] = dict(noreseat_vs_truth=compare(N, 0, A, 0), reseat_vs_truth=compare(Z1, 0, A, 0), noreseat_vs_reseat=compare(N, 0, Z1, 0), X0_minz_mm=dict(noreseat=1e3 * float(N["X0"][0][:, 2].min()), reseat=1e3 * float(Z1["X0"][0][:, 2].min())),
                     top_z_start_mm=dict(noreseat=1e3 * float(N["X0"][0][:, 2].max()), reseat=1e3 * float(Z1["X0"][0][:, 2].max()), truth=1e3 * float(A["X0"][0][:, 2].max())),
                     top_z_before_poke1_mm=dict(noreseat=1e3 * float(N["Xs"][0][list(N["keep"]).index(max(int(N["w0"]), int(N["runs"][0][0] - N["f0"] - 1)))][:, 2].max()),
                                                reseat=1e3 * float(Z1["Xs"][0][list(Z1["keep"]).index(max(int(Z1["w0"]), int(Z1["runs"][0][0] - Z1["f0"] - 1)))][:, 2].max())))
if have("c3_dist") and have("c1a"):
    D, A = L("c3_dist"), L("c1a"); res["C3_distorted"] = dict(compare(D, 0, A, 0), failed=D["failed"].tolist(), madd=float(D["madd"][0]), anchors=json.loads(str(D["anchors"])), anchors_truth=json.loads(str(A["anchors"])))
# C4 / C6
C4 = {}; J = {}
for par in ("gz", "gx", "sp", "hh"):
    if not have(f"c4_{par}"):
        continue
    Z = L(f"c4_{par}"); st = Z["steps"]; w0, w1 = int(Z["w0"]), int(Z["w1"]); nf = res.get("noise_floor", {}).get("force_rms_N", 0.0); tri = Z["tri"]; surf = Z["surf"]; rows = []; D = {}
    Nrm = np.stack([normals(Z["Xs"][0][k].astype(float), tri, surf) for k in range(Z["Xs"].shape[1])])
    for h in (0.005, 0.01, 0.02, 0.05):
        ip, im = int(np.where(np.isclose(st, h))[0][0]), int(np.where(np.isclose(st, -h))[0][0]); dF = (fz(Z, ip) - fz(Z, im))[w0:w1 + 1] / 2.0
        dS = np.einsum("fna,fna->fn", Z["Xs"][ip].astype(float) - Z["Xs"][im].astype(float), Nrm) / 2.0
        pk = [(float(fz(Z, ip)[i0:i1 + 1].max()) - float(fz(Z, im)[i0:i1 + 1].max())) / (2 * h) for i0, i1 in Z["runs"] - Z["f0"]]
        asym = rms((fz(Z, ip) + fz(Z, im) - 2 * fz(Z, 0))[w0:w1 + 1]) / max(rms(2 * dF), 1e-30)
        D[h] = (dF / h, dS / h); rows.append(dict(h=h, resp_force_rms_N=rms(dF), resp_over_floor=None if nf == 0 else rms(dF) / nf, resp_over_fallback=rms(dF) / 0.02, resp_surf_rms_mm=1e3 * rms(dS),
                                                 dpeak_dlog_N=pk, second_over_first=asym, failed=[int(Z["failed"][ip]), int(Z["failed"][im])]))
    hs = [0.005, 0.01, 0.02, 0.05]
    for a in range(3):
        rel = rms(D[hs[a]][0] - D[hs[a + 1]][0]) / max(rms(D[hs[a + 1]][0]), 1e-30); rows[a]["rel_diff_next"] = rel; rows[a + 1]["rel_diff_prev"] = rel
        rows[a]["rel_diff_next_surf"] = rms(D[hs[a]][1] - D[hs[a + 1]][1]) / max(rms(D[hs[a + 1]][1]), 1e-30)
    for r_ in rows:
        cons = min(r_.get("rel_diff_next", 9), r_.get("rel_diff_prev", 9)); big = r_["resp_force_rms_N"] >= 10 * max(nf, 0.0) if nf > 0 else r_["resp_force_rms_N"] >= 10 * 0.02
        r_["usable"] = bool(cons <= 0.10 and big); r_["consistency"] = cons
    us = [r_ for r_ in rows if r_["usable"]]; sel = min(us, key=lambda r_: r_["consistency"])["h"] if us else 0.01
    sel = float(os.environ.get("J0_SEL", sel))                                                            # post-hoc override (listed as a deviation)
    C4[par] = dict(rows=rows, usable_steps=[r_["h"] for r_ in us], selected=sel, selected_is_usable=bool(us), inst0_vs_c1a=compare(Z, 0, L("c1a"), 0)["force_rms_N"] if have("c1a") else None, wall=float(Z["wall"]))
    J[par] = D[sel]; nfr = Z["Xs"].shape[1]; nsf = len(surf)
if C4:
    res["C4"] = C4
if all(k in J for k in ("gz", "gx", "sp", "hh")):
    stride_w = np.sqrt(NOBS / nsf * (int(Z["w1"]) - int(Z["w0"]) + 1) / nfr)                             # surface nodes at the kept frames stand for 3000 points in every frame
    def col(p, both):
        f = J[p][0] / SIG_F; return np.r_[f, (J[p][1] / SIG_S * stride_w).ravel()] if both else f
    C6 = {}
    for both in (False, True):
        Jm = np.stack([col("sp", both), col("hh", both)], 1); Q, _ = np.linalg.qr(Jm); e = {}
        for g in ("gz", "gx"):
            v = col(g, both); pr = Q @ (Q.T @ v); e[g] = dict(cos_to_material_span=float(np.linalg.norm(pr) / np.linalg.norm(v)), cos_sp=float(v @ Jm[:, 0] / np.linalg.norm(v) / np.linalg.norm(Jm[:, 0])),
                                                              cos_hh=float(v @ Jm[:, 1] / np.linalg.norm(v) / np.linalg.norm(Jm[:, 1])), norm=float(np.linalg.norm(v)), norm_perp=float(np.linalg.norm(v - pr)))
        e["cos_gz_gx"] = float(col("gz", both) @ col("gx", both) / np.linalg.norm(col("gz", both)) / np.linalg.norm(col("gx", both))); e["cos_sp_hh"] = float(Jm[:, 0] @ Jm[:, 1] / np.linalg.norm(Jm[:, 0]) / np.linalg.norm(Jm[:, 1]))
        e["norm_sp"] = float(np.linalg.norm(Jm[:, 0])); e["norm_hh"] = float(np.linalg.norm(Jm[:, 1])); C6["force_and_surface" if both else "force_only"] = e
    res["C6"] = dict(C6, sigma_F_N=SIG_F, sigma_s_m=SIG_S, steps={p: C4[p]["selected"] for p in C4})
dd = {}
for t in ("gz-0.02", "gz+0.02", "g1-0.02", "g1+0.02"):
    if hd(t):
        dd[t] = drop_state(f"{OUT}/dr_j0_{t}.npz")
if len(dd) == 4 and "C1_drop" in res:
    a = res["C1_drop"]["a"]; fl = {k: abs(res["C1_drop"]["d_" + k]) for k in ("vz", "vh", "w")}; out = dict(states=dd, truth=a, floor=fl)
    for p in ("gz", "g1"):
        out[p] = {k: dict(central=(dd[f"{p}+0.02"][k] - dd[f"{p}-0.02"][k]) / 2, plus=dd[f"{p}+0.02"][k] - a[k], minus=dd[f"{p}-0.02"][k] - a[k],
                          over_floor=None if fl[k] == 0 else abs(dd[f"{p}+0.02"][k] - dd[f"{p}-0.02"][k]) / 2 / fl[k]) for k in ("vz", "vh", "w")}
    res["C4_drop"] = out
if os.path.exists(f"{OUT}/gpu.log"):
    import re
    res["gpu_s"] = float(sum(float(re.search(r"\| (\d+) s", l).group(1)) for l in open(f"{OUT}/gpu.log") if re.search(r"\| (\d+) s", l))); res["gpu_log"] = open(f"{OUT}/gpu.log").read().splitlines()
jdump(res, f"{OUT}/an_j0" + ("_sel" + os.environ["J0_SEL"] if "J0_SEL" in os.environ else "") + ".json"); print(json.dumps({k: (v if k in ("noise_floor", "gpu_s") else "...") for k, v in res.items()}, default=float))
