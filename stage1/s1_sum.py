"""Compact text summaries of the stage 1 outputs (for the report).  python s1_sum.py 1a|fric|1b|1c"""
import os, sys, json, numpy as np
OUT = os.path.expanduser("~/r2s_pokeflex/stage1/out"); w = sys.argv[1]
f = lambda x, n=2: "nan" if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f"{x:.{n}f}" if isinstance(x, (float, int, np.floating)) else str(x))
fl = lambda v, n=2: "[" + ",".join(f(float(x), n) for x in v) + "]"
if w == "1a":
    d = json.load(open(f"{OUT}/data1a.json")); a = d["1A1"]
    rows = a["rows"]; print("n pokes", len(rows))
    for k in ("o_in", "o_out", "v_in", "v_out"):
        x = np.array([r[k] for r in rows], float); print(k, "med", f(np.nanmedian(x)), "iqr", f(np.nanpercentile(x, 25)), f(np.nanpercentile(x, 75)), "n", int(np.isfinite(x).sum()))
    for tag in ("_main", "_prebase", "_thr3"):
        e = a["est" + tag]; p = e["pooled"]; l = e["pooled_loading_only"]
        print(tag, "joint s", f(p["s_mm"]), "se", f(p["se_s_mm"]), "D", f(p["D_ms"], 1), "se", f(p["se_D_ms"], 1), "ci", fl(e["boot_ci95_D_ms_joint"], 1), "rms", f(p["resid_rms_mm"]),
              "| load s", f(l["s_mm"]), "se", f(l["se_s_mm"]), "D", f(l["D_ms"], 1), "se", f(l["se_D_ms"], 1), "ci", fl(e["boot_ci95_D_ms_loading"], 1),
              "| perpoke D med", f(e["per_poke_D_ms_median"], 1), fl(e["per_poke_D_ms_iqr"], 1), "s med", f(e["per_poke_s_mm_median"]), fl(e["per_poke_s_mm_iqr"]))
        if tag == "_main":
            for n in e["per_take"]:
                pt, pl = e["per_take"][n], e["per_take_loading_only"][n]
                print("  T" + n, "n", pt["n"], "joint s", f(pt["s_mm"]), "D", f(pt["D_ms"], 1), "| load s", f(pl.get("s_mm")), "D", f(pl.get("D_ms"), 1))
    x = np.array([[r["o_in_extrap"], r["o_out_extrap"]] for r in rows], float); print("extrap o_in med", f(np.nanmedian(x[:, 0])), "o_out med", f(np.nanmedian(x[:, 1])))
    print("base drift post-pre med", f(np.median([r["pre_minus_post_base_N"] for r in rows])))
    print("D_hat_ms", f(a["D_hat_ms"], 1), "frames", f(a["D_hat_frames"], 2))
    b = d["1A2"]; print("flips", [(r["take"], r["poke"], round(r["tilt_max_deg"])) for r in b["rows"] if r["flipped"]])
    for nm in ("D0", "Dhat", "D2f"):
        o = b[nm]; print(nm, "n", o["n"], "med", f(o["median"], 3), "sd", f(o["sd"], 3), " ".join(f"{v}:{f(o['rho_' + v][0])}/p{f(o['rho_' + v][1], 3)}" for v in ("depth_mm", "edge_mm", "ecc_mm", "speed_mm_s", "order")),
              "R2", f(o["lm_depth_ecc_speed"]["R2"]), "R2(no speed)", f(o["lm_depth_ecc"]["R2"]))
    c = d["1A3"]; print("T8 corr", f(c["correction_mm"]), "lowpts", {k: round(v, 1) for k, v in c["fitted_low_point_all_dev_mm"].items()})
    for p in c["pokes"]:
        print("  T8 p", p["poke"], "data dep", f(p["data_depth_mm"], 1), "sim dep", f(p["sim_depth_before_mm"], 1), "->", f(p["sim_depth_after_mm"], 1), "peak meas/sim", f(p["peak_meas_N"], 1), f(p["peak_sim_before_N"], 1))
    for i in ("0", "1", "2"):
        e = d["1A4"][i]; dw = e["data_windows"]
        print("D%d" % (int(i) + 1), "v_j0 data", fl(dw["v_j0"]["med"], 3), "lo", fl(dw["v_j0"]["lo"], 3), "hi", fl(dw["v_j0"]["hi"], 3), "sim", fl(e["sim_start"]["v"], 3))
        print("   w_a data", fl(dw["w_a"]["med"]), "lo", fl(dw["w_a"]["lo"]), "hi", fl(dw["w_a"]["hi"]), "sim", fl(e["sim_start"]["w"]), "incons", e["inconsistent_v"], e["inconsistent_w"])
        if "D2_pose_sensitivity_vh" in e:
            print("   D2 vh", {k: (fl(v["vh_vec"], 3), f(v["vh"], 3)) for k, v in e["D2_pose_sensitivity_vh"].items()})
        g = d["1A5"][i]; da = g["data"]; s = g["sim_s1"]
        print("   rc data", fl(da["rc_mm"], 1), "lo", fl(da["rc_lo_mm"], 1), "hi", fl(da["rc_hi_mm"], 1), "|rc|", fl(da["rc_abs_mm"], 1), "resid", fl(da["resid_z_mNms"]), "tn", fl(da["tn_ratio"], 3), "h", f(da["h_mm"][0], 1))
        print("   rc sim", fl(s["rc_mm"], 1), "|rc|", fl(s["rc_abs_mm"], 1), "resid", fl(s["resid_z_mNms"]), "tn", fl(s["tn_ratio"], 3), "gap", f(s["gap_to_data_mm"], 1), "wb", f(s["wb_abs"][0], 1), "data wb", f(da["wb_abs"][0], 1))
        hk = s["hooks"]; print("   hooks P", fl(hk["P"], 3), "Ln", fl(hk["L_normal_mNms"]), "Lt", fl(hk["L_tangential_mNms"]), "ncen", fl(hk["normal_centroid_rel_com_mm"], 1), "rc_hooks", fl(hk["rc_from_hooks_at_contact_height_mm"], 1), "tn", f(hk["tn_ratio"], 3))
        print("   pose", {k: (fl(v["rc_mm"], 1), f(v["gap_to_data_mm"], 1), f(v["wb_abs"][0], 1)) for k, v in g["sim_pose"].items()})
elif w == "fric":
    for fn in ("fric.json", "fric2.json"):
        if not os.path.exists(f"{OUT}/{fn}"):
            continue
        d = json.load(open(f"{OUT}/{fn}")); print(fn, d.get("block", ""))
        for o in d["normal"]:
            print(" N mu", o["mu"], "vz", f(o["vz_rebound"], 4), "contact ms", f(o["contact_ms"], 2), "Wf", f(o["fric_work_J"], 4), "maxnode", o["max_node_fric_work"])
        for o in d["incline"]:
            print(" I mu", o["mu"], "th", o["theta"], "a", f(o["a_sim"], 4), "th", f(o["a_theory"], 4), "disp", f(o["disp_x_mm"], 1), "thc", f(o["theta_c_eff"], 2), "tilt", f(o.get("tilt_end_deg"), 1))
        print(" dice tilt", d.get("dice_tilt")); print(" checks", d["checks"])
elif w == "1b":
    d = json.load(open(f"{OUT}/an1b.json")); print("Dhat ms", f(d["D_hat_ms"], 1))
    for c, o in d["cases"].items():
        print(c, "peak", f(o["peak_sim_N"], 1), "dt", f(o["dt"] * 1e6, 2), "nodes", o["nodes"], "tets", o["tets"], "jmin", f(o["jmin_substep"], 3), "@", o["jmin_substep_frame"], "invfr", o["frames_with_inversion"],
              "invmax ml", f(o["inv_vol_max_ml"]), "@", o["inv_vol_max_frame"], "pen", f(o["end_pen_max_mm"]), "side_mag", f(o["side_share_mag_at_peak"]), "side_ax", f(o["side_share_axial_at_peak"], 3),
              "prof", f(o["profile_5080_median_mm"]), f(o["profile_5080_p90_mm"]), "tilt", f(o["tilt_max_deg"], 0), "flip", o["flipped"], "torus", f(o["torus_contacts_max"], 0))
        ue = o.get("under_end_face", {}); print("   under", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ue.items()})
        for nm in ("D0", "Dhat", "D2f"):
            q = o[nm]; print("  ", nm, "meas", f(q["peak_meas_N"], 1), "ratio", f(q["peak_ratio"], 3), "rmsL", f(q["rms_load_N"], 1), "biasL", f(q["bias_load_N"], 1), "rmsU", f(q["rms_unload_N"], 1), "biasU", f(q["bias_unload_N"], 1),
                  "SR m/s", f(q["slope_ratio_meas"]), f(q["slope_ratio_sim"]), "sep m/s", f(q["sep_depth_meas_mm"], 1), f(q["sep_depth_sim_mm"], 1), "diss m/s", f(q["loop_diss_meas"]), f(q["loop_diss_sim"]))
    for k in d:
        if k.startswith("richardson"):
            print(k, d[k])
    print("anchors T1p3 u9", d["cases"].get("T1p3_u9_f0_w2", {}).get("anchors"))
elif w == "1c":
    d = json.load(open(f"{OUT}/an1c.json"))
    for dn, blk in d.items():
        da = blk["data"]; print(dn, "data |w|", f(da["wb_abs"], 1), "w", fl(da["w_b"], 1), "vh", f(da["vh_b"], 2), "v", fl(da["v_b"], 2), "J", fl(da["J"], 3), "tn", f(da["tn_ratio"], 3), "rc", fl(da["rc_mm"], 1), "dL", fl(da["dL_mNms"], 1))
        for c, o in blk["cases"].items():
            h = o["hooks"]; e = o["energy"]
            print(" ", c, "dt", f(o["dt"] * 1e6, 2), "|w|", f(o["wb_abs"], 1), "w", fl(o["w_b"], 1), "vh", f(o["vh_b"], 2), "vz", f(o["vz_b"], 2), "J", fl(o["J"], 3), "tn", f(o["tn_ratio"], 3), "rc", fl(o["rc_mm"], 1),
                  "gap", f(o["gap_to_data_mm"], 1), "dL", fl(o["dL_mNms"], 1))
            print("     hooks Jt", f(h["Jt_abs"], 3), "Ln", f(h["L_normal_abs"], 1), "Lt", f(h["L_tangential_abs"], 1), "Ltot", fl(h["L_total_mNms"], 1), "ncen", f(h["normal_centroid_horiz_mm"], 1), "slip", f(h["slip_late_mps"], 2),
                  "stuck", f(h["stuck_frac_late"], 2), "area cm2", f(h["area_max_cm2"], 1), "pen", f(h["pen_max_mm"], 2), "dur", f(h["duration_ms"], 1), "fricmax", h["fric_work_max_node"])
            print("     energy KE0", f(e["KE_before_J"], 3), "KE1", f(e["KE_after_J"], 3), "fric", f(e["friction_J"], 3), "ve", f(e["viscoelastic_plus_prony_J"], 3), "psi1", f(e["psi_after_J"], 3), "dPE", f(e["PE_change_J"], 3),
                  "drag", f(e["drag_J"], 4), "closure", f(e["closure_J"], 6), "| edge Jmin", f(o["edge"]["J_min_substep"], 3), "lam_min", f(o["edge"].get("lam_min"), 3), "inv", o["edge"]["inverted_tets"])
