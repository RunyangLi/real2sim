"""Stage 1C analysis (CPU): D1 and D3, 8 cases each plus the elastic frictionless twins. Writes out/an1c.json and out/an1c.npz.
Per case: the stage 0 / 1A.5 pipeline on the simulated rigid poses (data frames before the start frame, 6 window variants) -> v, omega after the
impact, net impulse P, angular impulse L about the centre, equivalent contact point and its distance to the measured one, |P_t| / |P_n|;
hook records of the first contact episode -> normal / tangential impulses and their angular parts, normal centroid, contact area, late slip and
stuck share, energy budget; edge elements -> minimum J and principal stretches at the frame of peak contact.
"""
import os, sys, json, numpy as np
PH = os.path.expanduser("~/r2s_pokeflex/phys"); S1 = os.path.expanduser("~/r2s_pokeflex/stage1"); OUT = S1 + "/out"
sys.path.insert(0, PH)
import drop_data as DD, drop_sim as DS
from drop_eval import DropProblem
from scipy.spatial.transform import Rotation as Rot

M9 = np.load(f"{PH}/takes/dice_mesh_u9.npz"); H, RAD = M9["H"].astype(float), float(M9["RAD"])
dp = DropProblem(f"{PH}/takes/FoamDice_drops.npz", f"{PH}/takes/dice_mesh_u9.npz", f"{PH}/takes/drop_poses.npz", f"{PH}/takes/drop_flight.npz")
FL = np.load(f"{PH}/takes/drop_flight.npz"); G, K = dp.g_eff, dp.k; FPSD = 60.0; MASS = 0.140
A = json.load(open(f"{OUT}/data1a.json")); A5 = A["1A5"]
DROPS = {"D1": 0, "D3": 2}
CASES = [(lev, wc, mu) for lev in ("u9", "e45") for wc in (2e4, 4e4) for mu in (0.3, 0.6)] + [("u9", 2e4, "el"), ("e45", 4e4, "el")]
VAR = [(thr, nf) for thr in (0.02, 0.03, 0.04) for nf in (8, 5)]


def support(R, t):
    d = R.T @ np.array([0, 0, -1.0]); q = np.sign(d) * (H - RAD) + RAD * d / np.linalg.norm(d); return R @ q + t


def windows(R, t, low, thr, nfit, start=0):
    n = len(t); j = start
    while j < n and low[j] > thr:
        j += 1
    a1 = j - 1; k = j
    while k < n and low[k] <= thr:
        k += 1
    b0 = k; e = b0
    while e + 1 < n and low[e + 1] > thr:
        e += 1
    a0 = max(start, a1 - nfit + 1) if nfit else start; b1 = min(e, b0 + nfit - 1) if nfit else min(e, b0 + 29)
    return a0, a1, b0, b1, j


def account(R, t, low, thr, nfit, Ib, start=0):
    a0, a1, b0, b1, jc = windows(R, t, low, thr, nfit, start)
    if a1 - a0 < 2 or b1 - b0 < 3:
        return None
    fpre = DD.fit_flights([t[a0:a1 + 1]], g_eff=G, k=K); s = fpre["states"][0]; _, vel = DD.flight(s[:3], s[3:], G, K, a1 - a0 + 1); v_a = vel[-1]
    fpost = DD.fit_flights([t[b0:b1 + 1]], g_eff=G, k=K); v_b = fpost["states"][0][3:]
    Ra, w_a = DropProblem._spin_fit(R[a0:a1 + 1]); Rb, w_b = DropProblem._spin_fit(R[b0:b1 + 1])
    Rb0 = Rot.from_rotvec(-w_b * (b1 - b0) / FPSD).as_matrix() @ Rb
    dtw = (b0 - a1) / FPSD; drag = MASS * K * 0.5 * (np.linalg.norm(v_a) * v_a + np.linalg.norm(v_b) * v_b) * dtw
    Jc = MASS * (v_b - v_a) + MASS * np.array([0, 0, G]) * dtw + drag
    dL = Rb0 @ Ib @ Rb0.T @ w_b - Ra @ Ib @ Ra.T @ w_a
    rg = support(Ra, t[a1]) - t[a1]; h = float(-rg[2])
    y = (dL[0] - h * Jc[1]) / Jc[2]; x = -(dL[1] + h * Jc[0]) / Jc[2]; resid = dL[2] - (x * Jc[1] - y * Jc[0])
    return dict(v_b=v_b, w_b=w_b, J=Jc, dL=dL, h=h, rc=np.array([x, y]), resid_z=float(resid), tn=float(np.hypot(Jc[0], Jc[1]) / Jc[2]))


def med(acc, k):
    return np.median([a[k] for a in acc if a is not None], 0)


res = {}; cur = {}
for dname, i in DROPS.items():
    st = dp.start[i]; j0 = st["j0"]; zf = st["zf"]; Pz = dp.poses[i]; R_d, t_d = Pz["R"], Pz["t"]
    st0 = [int(m_[1]) for m_ in FL["meta"] if int(m_[0]) == i][0]
    dat = A5[str(i)]["data"]; rc_data = np.array(dat["rc_mm"]); w_data = dat["wb_abs"][0]
    res[dname] = dict(data=dict(rc_mm=rc_data.tolist(), wb_abs=w_data, vh_b=dat["vh_b"][0], v_b=dat["v_b"], w_b=dat["w_b"], J=dat["J"], tn_ratio=dat["tn_ratio"][0],
                                dL_mNms=dat["dL_mNms"]), cases={})
    for lev, wc, mu in CASES:
        cname = f"{dname}_{lev}_w{int(wc / 1e4)}_m{mu if mu == 'el' else int(round(mu * 10))}"; fn = f"{OUT}/1c_{cname}.npz"
        if not os.path.exists(fn):
            continue
        Z = np.load(fn); V, T, tri = Z["V"], Z["T"], Z["tri"]
        ds = DS.DropSim(V, T, 0.140, tri=tri); Ib = ds.inertia(); m = ds.masses()
        Rs, cs = Z["R"], Z["c"]
        Rcat = np.concatenate([R_d[:j0], Rs]); tcat = np.concatenate([t_d[:j0], cs]); low = DD.low_point(Rcat, tcat, H, RAD) - zf
        acc = [account(Rcat, tcat, low, thr, nf, Ib, start=st0) for thr, nf in VAR]; good = [a for a in acc if a is not None]
        w_b = med(good, "w_b"); v_b = med(good, "v_b"); J = med(good, "J"); dL = med(good, "dL"); rc = 1e3 * med(good, "rc")
        wabs = float(np.median([np.linalg.norm(a["w_b"]) for a in good])); vh = float(np.median([np.hypot(*a["v_b"][:2]) for a in good]))
        out = dict(case=cname, level=lev, wc=wc, mu=mu, dt=float(Z["dt"]), sub=int(Z["sub"]), nodes=int(len(V)), tets=int(len(T)),
                   w_b=w_b.tolist(), wb_abs=wabs, wb_abs_range=[float(min(np.linalg.norm(a["w_b"]) for a in good)), float(max(np.linalg.norm(a["w_b"]) for a in good))],
                   v_b=v_b.tolist(), vh_b=vh, vz_b=float(v_b[2]), J=J.tolist(), dL_mNms=(1e3 * dL).tolist(), rc_mm=rc.tolist(), rc_abs_mm=float(np.hypot(*rc)),
                   gap_to_data_mm=float(np.hypot(*(rc - rc_data))), tn_ratio=float(np.median([a["tn"] for a in good])), resid_z_mNms=1e3 * float(np.median([a["resid_z"] for a in good])),
                   wb_ratio_to_data=wabs / w_data)
        # hooks: first contact episode
        rec = Z["rec"]; lo = int(Z["rec_lo"]); dt = float(Z["dt"]); Mt = float(Z["M"]); c_st = rec[:, 9:12] / Mt; on = np.where(rec[:, 0] > 0)[0]
        gaps = np.where(np.diff(on) * dt > 0.005)[0]; ep = on[: (gaps[0] + 1 if len(gaps) else len(on))]; e0, e1 = int(ep[0]), int(ep[-1])
        sl = slice(e0, e1 + 1); Jn = rec[sl, 0]; Jt = rec[sl, 1:3]; Sx = rec[sl, 3:6]; Lt = rec[sl, 6:9]; cc = c_st[sl]
        Ln = np.cross(Sx - cc * Jn[:, None], np.array([0, 0, 1.0])).sum(0); Ltc = (Lt - np.cross(cc, np.c_[Jt, np.zeros(len(Jt))])).sum(0)
        ncen = (Sx.sum(0) / Jn.sum()) - cc[len(cc) // 2]
        cumJ = np.cumsum(Jn) / Jn.sum(); late = cumJ > 0.8
        slip = rec[sl, 14] / np.maximum(rec[sl, 15], 1e-12); stuck = rec[sl, 13] / np.maximum(rec[sl, 12], 1)
        cen_tr = (Sx / np.maximum(Jn, 1e-30)[:, None]) - cc
        out["hooks"] = dict(duration_ms=1e3 * (e1 - e0 + 1) * dt, Jn=float(Jn.sum()), Jt=Jt.sum(0).tolist(), Jt_abs=float(np.hypot(*Jt.sum(0))),
                            L_normal_mNms=(1e3 * Ln).tolist(), L_tangential_mNms=(1e3 * Ltc).tolist(), L_total_mNms=(1e3 * (Ln + Ltc)).tolist(),
                            L_normal_abs=1e3 * float(np.linalg.norm(Ln[:2])), L_tangential_abs=1e3 * float(np.linalg.norm(Ltc[:2])),
                            normal_centroid_rel_com_mm=(1e3 * ncen).tolist(), normal_centroid_horiz_mm=1e3 * float(np.hypot(*ncen[:2])),
                            slip_late_mps=float(np.average(slip[late], weights=Jn[late])), stuck_frac_late=float(np.average(stuck[late], weights=Jn[late])),
                            area_max_cm2=1e4 * float(rec[sl, 17].max()), pen_max_mm=1e3 * float(rec[sl, 16].max()), contacts_max=int(rec[sl, 12].max()),
                            fric_work_max_node=float(rec[:, 20].max()), fric_work_episode_J=float(rec[sl, 19].sum()))
        # energy budget over the episode (from the step before contact to the end of the episode)
        b = max(e0 - 1, 0); KE0 = rec[b, 26]; PE = lambda k: Mt * G * c_st[k, 2]
        Wf, Wpen, Wfr, Wd, Wg = (float(rec[b + 1:e1 + 1, c].sum()) for c in (21, 18, 19, 22, 23))
        dpsi = rec[e1, 24] - rec[b, 24]; dEpen = rec[e1, 27] - rec[b, 27]
        out["energy"] = dict(KE_before_J=float(KE0), KE_after_J=float(rec[e1, 26]), PE_change_J=float(PE(e1) - PE(b)), psi_after_J=float(rec[e1, 24]), Epen_after_J=float(rec[e1, 27]),
                             friction_J=-Wfr, drag_J=-Wd, gravity_work_J=Wg, viscoelastic_plus_prony_J=float(-(Wf + Wpen) - dpsi - dEpen),
                             closure_J=float(rec[e1, 26] - KE0 - (Wf + Wpen + Wfr + Wd + Wg)))
        cur[f"{cname}_cen"] = 1e3 * cen_tr[:, :2]; cur[f"{cname}_Jn"] = Jn
        # edge elements: rest centroid within 25 mm of the support point at the start
        d = np.asarray(Z["start_R"]).T @ np.array([0, 0, -1.0]); q = np.sign(d) * (H - RAD) + RAD * d / np.linalg.norm(d)
        cen0 = V[T].mean(1) - ds.com; near = np.linalg.norm(cen0 - q, axis=1) < 0.025
        jr = Z["jrun"]; JFm = Z["JF"].astype(float)
        out["edge"] = dict(n_tets=int(near.sum()), J_min_substep=float(jr[near].min()), J_min_all=float(jr.min()), inverted_tets=int((jr < 0).sum()),
                           J_min_per_frame=[float(x) for x in JFm[:, near].min(1)])
        if "Xpk" in Z.files:
            X = Z["Xpk"].astype(float); sel = np.where(near)[0]
            Dm = np.transpose(V[T[sel, 1:]] - V[T[sel, :1]], (0, 2, 1)); Ds = np.transpose(X[T[sel, 1:]] - X[T[sel, :1]], (0, 2, 1)); Fm = Ds @ np.linalg.inv(Dm)
            lam = np.sqrt(np.clip(np.linalg.eigvalsh(np.transpose(Fm, (0, 2, 1)) @ Fm), 0, None))
            out["edge"].update(frame_peak=int(Z["kpk"]), lam_min=float(lam[:, 0].min()), lam_min_p10=float(np.percentile(lam[:, 0], 10)), J_min_peak=float(np.linalg.det(Fm).min()))
        res[dname]["cases"][cname] = out
        print(cname, "|w| %.1f (data %.1f) vh %.2f gap %.1f mm tn %.3f Ln %.1f Lt %.1f slip %.2f E_ve %.3f" % (
            wabs, w_data, vh, out["gap_to_data_mm"], out["tn_ratio"], out["hooks"]["L_normal_abs"], out["hooks"]["L_tangential_abs"], out["hooks"]["slip_late_mps"],
            out["energy"]["viscoelastic_plus_prony_J"]), flush=True)
json.dump(res, open(f"{OUT}/an1c.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))
np.savez_compressed(f"{OUT}/an1c.npz", **{k: np.asarray(v, float) for k, v in cur.items()})
print("an1c done")
