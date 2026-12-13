"""mpm0 analyses (CPU, read only on stages 1-5). Products: ~/r2s_pokeflex/mpm0/out
    python mpm_an.py takes TAKE LABEL:NAME ...   per-poke metrics of out/tk_NAME_T{TAKE}.npz with the stage 4/5 functions (s5_an.arch5, rec_metrics),
                                                 curves, ledger and fracture statistics -> out/an_takes_T{TAKE}.json; TAKE 1 adds the FEM archives of stage 5
                                                 (arch5_b5L9.json, arch5_b5L45.json) under the labels fem9, fem45
    python mpm_an.py drops NAME ...              D1: stage 3 drop accounting (through stage5/s5_drop.py) of out/dr_NAME_*.npz and of the FEM runs
                                                 stage5/out/dr_d51a_*.npz, dr_d51b_*.npz, energy breakdown -> out/an_drops.json
    python mpm_an.py untouched                   files of phys/ and stage1-5 newer than mpm0/recon.py (the first mpm0 file) -> out/an_untouched.json
T6 and T7 are never read (s4_runs.setup4 refuses them; the analysis only opens the takes named on the command line, which must be 1-5 or 8).
"""
import os, sys, json, glob, numpy as np
HOME = os.path.expanduser("~/r2s_pokeflex"); OUT = HOME + "/mpm0/out"; S5 = HOME + "/stage5"; S5OUT = S5 + "/out"
MODE = sys.argv[1] if len(sys.argv) > 1 else "none"


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


def stage5_an():
    _argv = sys.argv; sys.argv = ["s5_an.py", "none"]; sys.path[:0] = [S5]
    import s5_an as A5
    sys.argv = _argv; return A5


def rec_full(A5, o):
    for k in ("dep", "Fs0", "Fm", "prof_rings_mm"):
        o[k] = np.asarray(o[k], float)
    m = A5.rec_metrics(o); m.update(dep=o["dep"], Fs0=o["Fs0"], Fm=o["Fm"], kd=int(o["kd"]), i0=int(o["i0"]), i1=int(o["i1"]), rings_all=o["prof_rings_mm"],
                                    ringfrac=o.get("ringfrac"), s_rest_mm=o.get("s_rest_mm"), tag=o["tag"], take=int(o["take"]))
    return m


if MODE == "takes":
    n = int(sys.argv[2]); assert n in (1, 2, 3, 4, 5, 8), "development takes only"
    A5 = stage5_an(); res = dict(take=n, runs={}, tol=A5.TOL)
    for a in sys.argv[3:]:
        lab, name = a.split(":"); fn = f"{OUT}/tk_{name}_T{n}.npz"; Z = np.load(fn); X = np.load(fn.replace(".npz", "_ext.npz")); f0 = int(Z["f0"]); recs = A5.arch5(fn); rows = []
        cands = json.loads(str(Z["cands"])); F = Z["F"][0]; nf = F.shape[0]; Fsp = X["Fsplit"][0]
        for o in recs:
            if o.get("failed"):
                rows.append(dict(poke=int(o["poke"]), failed=True, fail_frame=int(o["fail_frame"]))); continue
            m = rec_full(A5, o); k0, k1 = m["i0"] - f0, min(m["i1"] - f0, nf - 1); sl = slice(max(k0, 0), k1 + 1); kp = max(k0, 0) + int(np.argmax(F[sl, 2]))
            m.update(n_frac_max=int(X["n_frac"][0, sl].max()), dmax_over_h=float(X["dmax"][0, sl].max() / float(X["h"])), madd_max_ext=float(Z["madd_frac"][0, sl].max()),
                     F_end_peak=float(Fsp[kp, 0, 2]), F_side_peak=float(Fsp[kp, 1, 2]), F_end=Fsp[sl, 0, 2], F_side=Fsp[sl, 1, 2], cmax_over_c0=float(X["cmax"][0, sl].max() / float(X["c0"])),
                     jmin_fr=X["jmin"][0, sl])
            rows.append(m)
        led = {k: X[k][0] for k in ("ke", "e_el", "e_pen", "w_int", "w_red", "work_stick", "comz", "n_frac", "dmax", "cmax")}; led["fric"] = X["lg"][0].sum(1); led["lg"] = X["lg"][0]
        run = dict(name=name, h=float(X["h"]), ppc=int(X["ppc"]) ** 3, cm=int(X["cm"]), n_particles=int(X["n_particles"]), dt_us=1e6 * float(X["dt0"]), wall=float(X["wall"]),
                   t_setup=float(X["t_setup"]), steps=int(X["steps"]), vol_err=float(X["vol"] / X["vol_ref"] - 1.0), cand=cands[0], failed=int(Z["failed"][0]), nf=nf, f0=f0,
                   win=Z["win"], runs=Z["runs"], pnum=Z["pnum"], js=Z["js"], pokes=rows, ledger=led, settle=json.loads(str(X["settle"])), anchors=json.loads(str(X["anchors"])),
                   F=F, tips_z=Z["tips"][:nf, 2], tilt_all=[float(np.degrees(np.arccos(np.clip((np.trace(Z["R"][0, 0].T @ Z["R"][0, k]) - 1) / 2, -1, 1)))) for k in range(nf)],
                   jmin_all=X["jmin"][0], steps_frame=X["nsteps_frame"])
        if "frac_frame" in X.files:
            k = int(X["frac_frame"]); tip = Z["tips"][k]; ax = Z["axes"][k] / np.linalg.norm(Z["axes"][k]); xw = X["frac_world"].astype(float); d = xw - tip; s = d @ ax
            R0 = Z["R"][0, 0]; iv = int(np.argmax(np.abs(R0[2, :]))); sg = float(np.sign(R0[2, iv])); xb = X["frac_body"].astype(float); Hh = np.asarray(Z["H"], float)
            run["fracture"] = dict(frame=k + f0, frame_rel=k, n=int(X["frac_n"]), radial_mm=1e3 * np.linalg.norm(d - s[:, None] * ax, axis=1), axial_mm=1e3 * s,
                                   depth0_mm=1e3 * (Hh[iv] - sg * xb[:, iv]), d_over_h=X["frac_d"] / float(X["h"]), tip=tip, axis=ax,
                                   poke=[int(p) for p, (i0, i1) in zip(Z["pnum"], Z["runs"]) if i0 - f0 <= k <= i1 - f0])
        res["runs"][lab] = run; print(lab, name, [(r["poke"], "failed" if r.get("failed") else (round(r["peak"], 2), round(r["slope"], 3), round(r["rmsL"], 2), round(r["rmsU"], 2),
                                                 None if r["sep"] is None else round(r["sep"], 1), round(r["dent"], 2), round(r["jmin"], 3), round(r["tilt"], 1), r["n_frac_max"])) for r in rows], flush=True)
    if n == 1:
        for lab, nm in (("fem9", "b5L9"), ("fem45", "b5L45")):
            fj = f"{S5OUT}/arch5_{nm}.json"
            if os.path.exists(fj):
                rows = [dict(poke=int(o["poke"]), failed=True) if o.get("failed") else rec_full(A5, o) for o in json.load(open(fj))]
                res["runs"][lab] = dict(name=nm, fem=True, pokes=rows, cand=rows[0].get("tag"))
                print(lab, nm, [(r["poke"], round(r["peak"], 2), round(r["slope"], 3), round(r["rmsL"], 2), round(r["rmsU"], 2), None if r["sep"] is None else round(r["sep"], 1),
                                 round(r["dent"], 2), round(r["jmin"], 3), round(r["tilt"], 1)) for r in rows if not r.get("failed")], flush=True)
    jdump(res, f"{OUT}/an_takes_T{n}.json")

elif MODE == "drops":
    _argv = sys.argv; sys.argv = ["s5_drop.py", "none", "x"]; sys.path[:0] = [S5]
    import s5_drop as D5
    sys.argv = _argv; G = D5.G["G"]; K = D5.G["K"]; res = dict(data=D5.data_block(0), g_eff=G, k_drag=K, cases=[])

    def episode(t, on):
        ix = np.where(on)[0]; gaps = np.where(np.diff(t[ix]) > 0.005)[0]; ep = ix[: (gaps[0] + 1 if len(gaps) else len(ix))]; return int(ep[0]), int(ep[-1])

    files = [(f, "mpm") for a in sys.argv[2:] for f in sorted(glob.glob(f"{OUT}/dr_{a}_*.npz"))] + [(f, "fem") for nm in ("d51a", "d51b") for f in sorted(glob.glob(f"{S5OUT}/dr_{nm}_*.npz"))]
    for fn, kind in files:
        Z = D5.case_p(fn); o = D5.drop_case(fn); o["file"] = os.path.basename(fn); o["kind"] = kind; o["p"] = D5.CUR_P[0]; rec = Z["rec"]; Mt = float(Z["M"]); dts = Z["dts"]
        tt = np.cumsum(dts) - dts[0]; c_st = rec[:, 9:12] / Mt
        if kind == "mpm":
            L = Z["ledger"]; cols = json.loads(str(Z["ledger_cols"])); q = {c: L[:, i] for i, c in enumerate(cols)}; e0, e1 = episode(q["t"], q["Fz"] > 0); b = max(e0 - 1, 0)
            vel = np.gradient(c_st, tt, axis=0); drag = float((Mt * K * np.linalg.norm(vel[b + 1:e1 + 1], axis=1) ** 3 * dts[b + 1:e1 + 1]).sum())
            W = q["w_int"][e1] - q["w_int"][b]; Wr = q["w_red"][e1] - q["w_red"][b]; fr = q["fric"][e1] - q["fric"][b]; dEl = q["e_el"][e1] - q["e_el"][b]
            g1 = float(json.loads(str(Z["case"]))["g1"]); dKE = q["ke"][e1] - q["ke"][b]; dPE = q["pot"][e1] - q["pot"][b]; dPen = q["e_pen"][e1] - q["e_pen"][b]
            o["energy"] = dict(KE_before_J=q["ke"][b], KE_after_J=q["ke"][e1], PE_change_J=dPE, elastic_after_J=q["e_el"][e1], Epen_after_J=q["e_pen"][e1], friction_J=fr, drag_J=drag,
                               maxwell_J=W - (1.0 - g1) * Wr, hysteresis_J=(1.0 - g1) * (Wr - dEl), stored_elastic_J=(1.0 - g1) * dEl, stress_work_J=W, viscoelastic_plus_prony_J=W - (1.0 - g1) * dEl, closure_J=dKE + dPE + dPen + W + fr + drag, t0_ms=1e3 * q["t"][e0], t1_ms=1e3 * q["t"][e1])
            o["numerics"] = dict(h=float(Z["h"]), steps=int(Z["steps"]), sec=float(Z["sec"]), dt_min_us=1e6 * float(q["dt"].min()), n_frac_max=int(q["n_frac"].max()), cmax=float(q["cmax"].max()))
            kk = np.linspace(0, len(L) - 1, min(len(L), 500)).astype(int); o["ledger"] = {c: q[c][kk] for c in ("t", "ke", "e_el", "e_pen", "w_int", "w_red", "fric", "pot", "Fz")}
        elif rec.shape[1] >= 28:
            e0, e1 = episode(tt, rec[:, 0] > 0); b = max(e0 - 1, 0); KE0 = rec[b, 26]; Wf, Wpen, Wfr, Wd, Wg = (float(rec[b + 1:e1 + 1, c].sum()) for c in (21, 18, 19, 22, 23))
            dpsi = rec[e1, 24] - rec[b, 24]; dEpen = rec[e1, 27] - rec[b, 27]
            o["energy"] = dict(KE_before_J=float(KE0), KE_after_J=float(rec[e1, 26]), PE_change_J=float(Mt * G * (c_st[e1, 2] - c_st[b, 2])), elastic_after_J=float(rec[e1, 24]),
                               Epen_after_J=float(rec[e1, 27]), friction_J=-Wfr, drag_J=-Wd, viscoelastic_plus_prony_J=float(-(Wf + Wpen) - dpsi - dEpen),
                               closure_J=float(rec[e1, 26] - KE0 - (Wf + Wpen + Wfr + Wd + Wg)), t0_ms=1e3 * float(tt[e0]), t1_ms=1e3 * float(tt[e1]))
        res["cases"].append(o); c = o["case"]; d = res["data"]; e = o.get("energy", {})
        print(kind, o["file"][3:-4], "g1", c.get("g1"), "| |w| %.2f (%.2f) vz %.3f (%.3f) vh %.3f (%.3f) | Jn %.4f Jt %.4f dur %.1f ms | jmin %.3f" % (
            o["wb_abs"], d["wb_abs"], o["vz_b"], d["vz_b"], o["vh_b"], d["vh_b"], o["hooks"]["Jn"], o["hooks"]["Jt_abs"], o["hooks"]["duration_ms"], o["jmin"]),
            "| E", {k: round(float(v), 4) for k, v in e.items() if k.endswith("_J")}, flush=True)
    jdump(res, f"{OUT}/an_drops.json")

elif MODE == "untouched":
    ref = os.path.getmtime(HOME + "/mpm0/recon.py"); newer = []; count = 0
    for d in ("phys", "stage1", "stage2", "stage3", "stage4", "stage5"):
        for root, _, fs in os.walk(f"{HOME}/{d}"):
            for f in fs:
                count += 1; p = os.path.join(root, f)
                if os.path.getmtime(p) > ref:
                    newer.append(os.path.relpath(p, HOME))
    data = [p for p in glob.glob(HOME + "/../pokeflex_data/**", recursive=True) if os.path.isfile(p) and os.path.getmtime(p) > ref]
    res = dict(reference="mpm0/recon.py", reference_mtime=ref, files_checked=count, newer=newer, newer_no_pycache=[p for p in newer if "__pycache__" not in p], raw_data_newer=len(data))
    print(res["files_checked"], "files | newer than the first mpm0 file:", res["newer_no_pycache"], "| pycache", len(newer) - len(res["newer_no_pycache"]), "| raw data newer", len(data))
    jdump(res, f"{OUT}/an_untouched.json")
print("done", MODE, flush=True)
