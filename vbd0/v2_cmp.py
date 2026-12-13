"""V2: VBD forward vs the V0 explicit reference (metrics of docs/vbd0_rules.md section 5).  python v2_cmp.py TAKE TAG [TAG_REFINED]
Reads out/vbd_{TAG}.npz, out/v0_ref.npz, the 8 explicit reference runs in cache/ (full force vectors) and the stick trajectory. Writes out/v2_{TAG}.json."""
import os, sys, json, glob, numpy as np
HOME = os.path.expanduser("~/r2s_pokeflex"); A0 = HOME + "/vbd0"; AG = HOME + "/agent0"; take = int(sys.argv[1]); tag = sys.argv[2]
ref = np.load(A0 + "/out/v0_ref.npz"); Fz8 = ref[f"F_T{take}"]; Xr = ref[f"Xmean_T{take}"].astype(float); tr = np.load(f"{AG}/scenarios/secret/traj_T{take}.npz"); tips = tr["tips"].astype(float); axes = tr["axes"].astype(float)
runs = []
for f in sorted(glob.glob(A0 + "/cache/fw_*.npz")):
    z = np.load(f)
    if int(z["take"]) == take and z["F"].shape[0] == Fz8.shape[1] and np.abs(Fz8 - z["F"][:, 2]).max(1).min() < 1e-12:
        runs.append(z["F"].astype(float))
assert len(runs) == 8, len(runs)
Fa8 = np.array([(F * axes).sum(1) for F in runs]); Fa_ref = Fa8.mean(0); floor_a = float(np.sqrt((Fa8.std(0, ddof=1) ** 2).mean())); v0 = json.load(open(A0 + "/out/v0.json"))
nf = len(Fa_ref); on = Fa_ref > 0.3; pokes = []; k = 0
while k < nf:
    if on[k]:
        j = k
        while j + 1 < nf and on[j + 1]:
            j += 1
        pokes.append((k, j)); k = j + 1
    else:
        k += 1


def kabsch(P, Q):
    """Rigid (R, t) with P R^T + t ~ Q."""
    pc, qc = P.mean(0), Q.mean(0); U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc)); d = np.sign(np.linalg.det(Vt.T @ U.T)); R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - pc @ R.T


def metrics(tg):
    z = np.load(f"{A0}/out/vbd_{tg}.npz"); F = z["F"].astype(float); Xv = z["Xs"].astype(float); Fa = (F * axes).sum(1); out = dict(tag=tg, wall_s=float(z["wall"]), sub=int(z["sub"]), jmin=float(z["jmin"]), pokes=[])
    out["force_rms_all"] = float(np.sqrt(((Fa - Fa_ref) ** 2).mean())); out["force_rms_contact"] = float(np.sqrt(((Fa - Fa_ref)[on] ** 2).mean())); out["fz_rms_all"] = float(np.sqrt(((F[:, 2] - Fz8.mean(0)) ** 2).mean()))
    nw = z["newton"]; out["newton_hist"] = np.bincount(nw).tolist(); out["newton_mean"] = float(nw.mean()); out["not_converged"] = int((z["res"] > float(z["tol"])).sum()); out["res_max"] = float(z["res"].max())
    out["matvecs"] = int(z["mv"].sum()); out["factorisations"] = int(z["fac"].sum()); out["steps"] = int(len(nw)); out["Fa"] = Fa.tolist()
    for p, (a, b) in enumerate(pokes):
        kp = a + int(np.argmax(Fa_ref[a:b + 1])); kv = a + int(np.argmax(Fa[a:b + 1])); d = dict(frames=[a, b], peak_frame_ref=kp, peak_ref=float(Fa_ref[kp]), peak_vbd=float(Fa[a:b + 1].max()), peak_frame_vbd=kv)
        d["peak_rel"] = (d["peak_vbd"] - d["peak_ref"]) / d["peak_ref"]; d["rms_load"] = float(np.sqrt(((Fa - Fa_ref)[a:kp + 1] ** 2).mean())); d["rms_unload"] = float(np.sqrt(((Fa - Fa_ref)[kp:b + 1] ** 2).mean()))
        dist = np.linalg.norm(Xr[kp] - tips[kp], axis=1); far = dist > 0.040; near = dist < 0.025; R, t = kabsch(Xv[kp][far], Xr[kp][far]); Xa = Xv[kp] @ R.T + t
        d["pit_rms_mm"] = float(1e3 * np.sqrt(((Xa[near] - Xr[kp][near]) ** 2).sum(1).mean())); d["pit_nodes"] = int(near.sum()); d["far_fit_rms_mm"] = float(1e3 * np.sqrt(((Xa[far] - Xr[kp][far]) ** 2).sum(1).mean()))
        fr = min(b + 5, (pokes[p + 1][0] - 1) if p + 1 < len(pokes) else nf - 1, nf - 1); dep = []
        for X in (Xr, Xv):                                                                              # dent depth of each solution in its own start-frame body frame
            dd = np.linalg.norm(X[kp] - tips[kp], axis=1); fr_far = dd > 0.040; sel = dd < 0.010; R, t = kabsch(X[fr][fr_far], X[0][fr_far]); disp = X[fr] @ R.T + t - X[0]
            Rp, _ = kabsch(X[kp][fr_far], X[0][fr_far]); dep.append(float(-1e3 * (disp[sel] @ (Rp @ axes[kp])).mean()) if sel.any() else float("nan"))
        d["dent_frame"] = int(fr); d["dent_ref_mm"] = dep[0]; d["dent_vbd_mm"] = dep[1]; d["dent_diff_mm"] = dep[1] - dep[0]; out["pokes"].append(d)
    return out


m = metrics(tag); floor = v0["floor"] if "floor" in v0 else None; thr_rms = max(1.0, 2.0 * floor_a)
m["floor_axial_N"] = floor_a; m["thr_force_rms_N"] = thr_rms
m["judge"] = dict(peaks=bool(all(abs(p["peak_rel"]) <= 0.03 for p in m["pokes"])), force_rms=bool(all(max(p["rms_load"], p["rms_unload"]) <= thr_rms for p in m["pokes"])),
                  dent=bool(all(abs(p["dent_diff_mm"]) <= 0.5 for p in m["pokes"])), pit=bool(all(p["pit_rms_mm"] <= 1.0 for p in m["pokes"])))
print(f"take {take} tag {tag}: steps {m['steps']} newton mean {m['newton_mean']:.2f} not converged {m['not_converged']} res max {m['res_max']:.1e} wall {m['wall_s']:.0f}s jmin {m['jmin']:.3f}")
print(f"force rms (axial): all {m['force_rms_all']:.3f} contact {m['force_rms_contact']:.3f} N | axial noise floor {floor_a:.3f} N, threshold {thr_rms:.2f} N")
for i, p in enumerate(m["pokes"]):
    print(f" poke {i+1} frames {p['frames']}: peak ref {p['peak_ref']:.2f} vbd {p['peak_vbd']:.2f} ({100*p['peak_rel']:+.1f}%) rms load {p['rms_load']:.2f} unload {p['rms_unload']:.2f} N | pit {p['pit_rms_mm']:.2f} mm ({p['pit_nodes']} nodes, far fit {p['far_fit_rms_mm']:.2f}) | dent ref {p['dent_ref_mm']:.2f} vbd {p['dent_vbd_mm']:.2f} diff {p['dent_diff_mm']:+.2f} mm")
print("judge", m["judge"])
if len(sys.argv) > 3:
    m2 = metrics(sys.argv[3]); Fa, Fb = np.array(m["Fa"]), np.array(m2["Fa"]); pk = [abs(q["peak_vbd"] - p["peak_vbd"]) / p["peak_vbd"] for p, q in zip(m["pokes"], m2["pokes"])]
    m["refine"] = dict(tag=sys.argv[3], peak_change=pk, force_rms_change=float(np.sqrt(((Fa - Fb) ** 2).mean())), ok=bool(max(pk) <= 0.01 and np.sqrt(((Fa - Fb) ** 2).mean()) <= 0.2))
    print("refinement", tag, "->", sys.argv[3], "peak change %", np.round(100 * np.array(pk), 2).tolist(), "force rms change", round(m["refine"]["force_rms_change"], 3), "N ok", m["refine"]["ok"])
json.dump(m, open(f"{A0}/out/v2_{tag}.json", "w"), indent=1)
