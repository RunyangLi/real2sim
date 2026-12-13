"""Outer loop of the identification: an agent picks one structural edit per round from a fixed menu; the inner fit and
the evaluator are numerical and cannot be changed by the agent. An edit is kept only if the validation objective drops.

    fit: pokes 1-2    acceptance gate: poke 3    final test: poke 4 (only touched in the final report)
"""
import argparse, json, os, re, time, urllib.request, urllib.error
import numpy as np
import physid as PI

MENU = {
    "free_nu": "Poisson's ratio becomes a free parameter (sweep 0.0, 0.1, 0.2, 0.3, 0.4). Needs new simulations.",
    "free_mu": "Stick-foam friction coefficient becomes a free parameter (sweep 0.1 to 0.9). Needs new simulations.",
    "free_rho": "Density becomes a free parameter (x1 or x3 of the weighed mass). Needs one new simulation.",
    "tip_offset": "Add a vertical offset of the stick tip relative to the mesh (stick 0 to 16 mm lower than recorded), i.e. a calibration error. Needs new simulations.",
    "skin": "Add a stiffer surface layer one cell (5 mm) thick; stiffness ratio skin/core swept over 3, 10, 30. Needs new simulations.",
    "relax1": "Add one viscoelastic relaxation term (fraction g1, time tau1 from 0.003 to 3 s) to the force model. No simulation needed.",
    "relax2": "Add a second, slow relaxation term (tau2 3 to 100 s) so the body stays softer after each poke. Requires relax1. No simulation needed.",
    "relax_spectrum": "Replace the relaxation terms by a broad spectrum: three terms at fixed times 3 ms, 30 ms and 0.3 s with fitted weights, so the "
                      "energy loss depends little on how fast and how long the body is loaded (drops are short stiff impacts, pokes are slow). "
                      "No poke simulation needed.",
    "stop": "Stop: no remaining edit is expected to lower the validation objective.",
}
PARAM = dict(free_nu="nu", free_mu="mu", free_rho="rho", tip_offset="delta", skin="skin")
SYSTEM = ("You are the model-structure agent in a physical parameter identification pipeline. Object: a soft foam dice (160 mm cube, 140 g) "
          "poked vertically from above, up to 87 mm deep, by a robot stick of 10 mm radius (PokeFlex dataset); the recorded data are the stick path, the "
          "force on the stick, and per-frame surface meshes from a multi-camera capture. A tetrahedral FEM simulation replays the pokes on the "
          "dataset rest mesh. A fixed numerical evaluator scores every structure with J = (force rms / 3 N)^2 + (surface distance rms / 2 mm)^2 + "
          "(tracking error rms / 3 mm)^2 for the pokes, plus (centre-height error rms / 10 mm)^2 for every dropping take in the set; you cannot change it. "
          "The dice rests on a table (friction 0.3, not glued) and is placed where the meshes show it before each poke. The same dice was also dropped "
          "onto the floor (three takes, impact speed about 5 m/s, 60 fps surface meshes, no force): a dynamic simulation with the SAME modulus, Poisson "
          "ratio and relaxation terms replays each drop and its bounce is compared with the data. The drops respond to stiffness and relaxation at "
          "5-20 ms, the pokes at 0.03-1 s. Continuous parameters are fitted numerically (Young's modulus E in closed form from the poke force; the "
          "relaxation terms are chosen jointly on the poke force and the fitted drop). "
          "Each round you choose exactly ONE edit from the menu, or 'stop'. The edit is kept only if the validation J drops by at least 3 % and the "
          "training J also drops. Base your choice on the diagnostics. Reply with a JSON object only: "
          '{"choice": "<menu key>", "reason": "<one or two sentences that name the diagnostic you rely on>"}')


def llm(messages, model, timeout=300):
    base = os.environ["OPENAI_BASE_URL"].rstrip("/"); key = os.environ["OPENAI_API_KEY"]
    hdr = {"Content-Type": "application/json", "Authorization": "Bearer " + key}

    def post(path, body):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers=hdr)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    try:
        return post("/chat/completions", {"model": model, "messages": messages})["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        msg = e.read()[:300].decode("utf-8", "replace"); print(f"   chat/completions failed: HTTP {e.code} {msg}", flush=True)
    j = post("/responses", {"model": model, "input": messages})
    if j.get("output_text"):
        return j["output_text"]
    return "".join(c.get("text", "") for o in j.get("output", []) for c in (o.get("content") or []) if isinstance(c, dict))


def fmt_drop(s):
    d = s.get("drop")
    if not d:
        return ""
    r = lambda v: [round(float(x), 1) for x in v]
    return (f" | drop {d['ids']}: centre-height error rms {r(d['rH'])} mm, apex error {r(d['apex'])} mm (simulated minus measured), "
            f"surface distance rms {r(d['rD'])} mm; J of the pokes alone {s['J_poke']:.2f}")


def fmt_set(s):
    return (f"J {s['J']:.2f} | force rms {s['rF']:.2f} N | surface distance mean {s['dist']:.2f} mm (rms {s['rS']:.2f}) | tracking error mean {s['track']:.2f} mm "
            f"(rms {s['rT']:.2f}; observed motion of the tracked points {s['obs_motion']:.2f} mm)" + fmt_drop(s))


def fmt_diag(s):
    b = s["bias"]
    return (f"vertical force bias (model minus measured): loading shallow (<25 mm) {b['shallow']:+.1f} N, loading deep {b['deep']:+.1f} N, unloading {b['unload']:+.1f} N; "
            f"peak force error per poke {s['peak_err_pct']} %; at the deepest frame the measured surface is {s['gap_near']:+.1f} mm relative to the simulated "
            f"surface 15-40 mm from the stick axis and {s['gap_far']:+.1f} mm at 50-80 mm (negative = real surface lower); worst element volume ratio {s['minJ']:.2f}")


def describe(spec, ev):
    sp = spec["sim"]; terms = ev["terms"]
    t = "none" if not terms else "; ".join(f"g{i+1} {g:.2f}, tau{i+1} {tau:g} s" for i, (g, tau) in enumerate(terms))
    r = ev["rng"]
    return (f"simulation parameters: nu {sp['nu']}, stick friction {sp['mu']}, table friction {sp.get('fl', -1):g}, tip offset {1e3*sp['delta']:.0f} mm, skin/core stiffness ratio {sp['skin']:g}, density x{sp['rho']:g}; "
            f"relaxation terms: {t}; fitted E (instantaneous) {ev['E']/1e3:.1f} kPa, long-term {ev['E_inf']/1e3:.1f} kPa "
            f"(sets with force rms within 5 % of the best: E {r['E_inst'][0]/1e3:.0f}-{r['E_inst'][1]/1e3:.0f} kPa"
            + (f", tau1 {r['tau1'][0]:g}-{r['tau1'][1]:g} s" if "tau1" in r else "") + (f", tau2 {r['tau2'][0]:g}-{r['tau2'][1]:g} s" if "tau2" in r else "") + ")")


def candidate(pr, spec, choice, log):
    """Inner step for one edit: sweep the freed parameter (others kept), re-fit the force model, return the best candidate."""
    if choice in ("relax1", "relax2", "relax_spectrum"):
        new = dict(sim=dict(spec["sim"]), relax={"relax1": 1, "relax2": 2, "relax_spectrum": 3}[choice])
        return new, pr.evaluate(new), None
    name = PARAM[choice]; rows = []; cands = []
    for v in PI.GRIDS[name]:
        c = dict(sim=dict(spec["sim"]), relax=spec["relax"]); c["sim"][name] = v; cands.append(c)
    pr.ensure([c["sim"] for c in cands], (1, 2, 3))
    best = None
    for c in cands:
        ev = pr.evaluate(c); tr = ev["sets"]["train"]
        rows.append(dict(value=c["sim"][name], J_train=tr["J"], rF=tr["rF"], rS=tr["rS"], rT=tr["rT"], E_kPa=ev["E"] / 1e3, J_val=ev["sets"]["val"]["J"]))
        if best is None or tr["J"] < best[1]["sets"]["train"]["J"]:
            best = (c, ev)
    jmin = min(r["J_train"] for r in rows); near = [r["value"] for r in rows if r["J_train"] <= 1.1 * jmin]
    sweep = dict(param=name, rows=rows, near=near)
    log("   sweep of " + name + ": " + "; ".join(f"{r['value']:g} -> J_train {r['J_train']:.2f} (force {r['rF']:.2f} N, surface {r['rS']:.2f} mm, track {r['rT']:.2f} mm, E {r['E_kPa']:.1f} kPa)" for r in rows))
    log(f"   values with J_train within 10 % of the best: {near}")
    return best[0], best[1], sweep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("take"); ap.add_argument("--frames", required=True); ap.add_argument("--tracks", default=None); ap.add_argument("--mesh_dir", default=None)
    ap.add_argument("--cell", type=float, default=0.005); ap.add_argument("--out", default="out/agent"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--substeps", type=int, default=20); ap.add_argument("--iters", type=int, default=40); ap.add_argument("--device", default=None)
    ap.add_argument("--policy", default="llm", help="llm, or a comma list of menu keys to replay"); ap.add_argument("--model", default="gpt-6.1-sol")
    ap.add_argument("--drops", default=None); ap.add_argument("--drop_mesh", default=None); ap.add_argument("--drop_poses", default=None)
    ap.add_argument("--drop_flight", default=None); ap.add_argument("--drop_workers", type=int, default=56)
    ap.add_argument("--drop_cv", action="store_true"); ap.add_argument("--fl", type=float, default=0.3); ap.add_argument("--al", type=float, default=2.0)
    ap.add_argument("--rounds", type=int, default=8); ap.add_argument("--gate", type=float, default=0.03); ap.add_argument("--ping", action="store_true")
    a = ap.parse_args()
    if a.ping:
        print("reply:", llm([{"role": "user", "content": 'Reply with the JSON object {"ok": true} only.'}], a.model)[:200]); return
    os.makedirs(a.out, exist_ok=True); logf = open(a.out + "/log.txt", "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    pr = PI.Problem(a.take, a.frames, a.tracks, a.mesh_dir, cell=a.cell, out=a.out, workers=a.workers, substeps=a.substeps, iters=a.iters, device=a.device)
    START = dict(PI.DEFAULT_SIM, fl=a.fl, al=a.al)
    if a.drops:
        import drop_eval as DE
        pr.attach_drops(DE.DropProblem(a.drops, a.drop_mesh, a.drop_poses, a.drop_flight), {"train": (0,), "val": (1,), "test": (2,)}, a.drop_workers)
    if a.drops and a.drop_cv:
        pr.evaluate = lambda spec, fit=(1, 2), sets=None: pr.evaluate_cv(spec, fit=fit)
    TRL = "pokes 1-2, all three drops" if a.drop_cv else "pokes 1-2, drop 1"
    VAL = "poke 3; each drop predicted from the fit on the other two drops, mean over the three folds" if a.drop_cv else "poke 3, drop 2"
    SYS = SYSTEM + (" Validation is leave-one-drop-out: each drop is predicted by the material fitted to pokes 1-2 and the other two drops; "
                    "the validation J is the mean over the three folds (each with poke 3). The test set is poke 4." if a.drop_cv else "")
    log(f"=== agent loop, policy {a.policy}, model {a.model if a.policy == 'llm' else '-'}; mesh {len(pr.V)} nodes, {len(pr.T)} tets, {len(pr.surf)} surface nodes; "
        f"pokes (frames) {[(i0+1, i1+1) for i0, i1 in pr.runs]}; tracks {'yes' if pr.trk is not None else 'no'}; device {pr.device}")
    spec = dict(sim=dict(START), relax=0); ev = pr.evaluate(spec); hist = []; scripted = [] if a.policy == "llm" else a.policy.split(",")
    log("start structure: " + describe(spec, ev)); log("   train: " + fmt_set(ev["sets"]["train"])); log("   val:   " + fmt_set(ev["sets"]["val"]))
    status = {k: "not tried" for k in MENU if k != "stop"}; sweeps = {}
    for rnd in range(1, a.rounds + 1):
        user = ("MENU\n" + "\n".join(f"- {k}: {v} [status: {status.get(k, '-')}]" for k, v in MENU.items())
                + "\n\nCURRENT STRUCTURE\n" + describe(spec, ev)
                + "\ntrain (" + TRL + "): " + fmt_set(ev["sets"]["train"]) + "\n   " + fmt_diag(ev["sets"]["train"])
                + "\nvalidation (" + VAL + "): " + fmt_set(ev["sets"]["val"]) + "\n   " + fmt_diag(ev["sets"]["val"])
                + "\n\nHISTORY\n" + ("\n".join(h["line"] for h in hist) if hist else "none yet")
                + f"\n\nRounds left including this one: {a.rounds - rnd + 1}. Choose one menu key.")
        if a.policy == "llm":
            choice, reason = None, ""
            for attempt in range(2):
                try:
                    txt = llm([{"role": "system", "content": SYS}, {"role": "user", "content": user}], a.model)
                    m = re.search(r"\{.*\}", txt, re.S); j = json.loads(m.group(0)); choice, reason = str(j.get("choice")), str(j.get("reason", ""))
                except Exception as e:
                    log(f"   agent call failed ({type(e).__name__}: {str(e)[:200]})"); choice = None
                if choice in MENU and not (choice == "relax2" and spec["relax"] != 1) and not (choice in ("relax1", "relax2", "relax_spectrum") and status[choice] == "accepted"):
                    break
                user += f"\n\nYour previous reply was not usable (choice {choice!r}). Reply with one valid, available menu key as JSON."; choice = None
            if choice is None:
                choice, reason = "stop", "no valid reply from the agent"
        else:
            choice = scripted[rnd - 1] if rnd - 1 < len(scripted) else "stop"; reason = "scripted"
        log(f"--- round {rnd}: agent chooses {choice} | reason: {reason}")
        if choice == "stop":
            hist.append(dict(round=rnd, choice=choice, reason=reason, accepted=None, line=f"round {rnd}: stop")); break
        t0 = time.time(); new, nev, sweep = candidate(pr, spec, choice, log)
        if sweep:
            sweeps[sweep["param"]] = sweep
        jt0, jv0 = ev["sets"]["train"]["J"], ev["sets"]["val"]["J"]; jt1, jv1 = nev["sets"]["train"]["J"], nev["sets"]["val"]["J"]
        changed = new != spec; ok = bool(changed and jv1 <= (1 - a.gate) * jv0 and jt1 < jt0)
        line = (f"round {rnd}: {choice}" + (f" (best value {new['sim'][PARAM[choice]]:g}; near-optimal values {sweep['near']})" if sweep else "")
                + f" -> J_train {jt0:.2f} -> {jt1:.2f}, J_val {jv0:.2f} -> {jv1:.2f}: {'ACCEPTED' if ok else 'rejected'}"
                + ("" if changed else " (best value equals the current one)"))
        log("   " + line + f" | {time.time()-t0:.0f} s")
        hist.append(dict(round=rnd, choice=choice, reason=reason, accepted=ok, J_train=[jt0, jt1], J_val=[jv0, jv1], sweep=sweep, line=line))
        status[choice] = "accepted" if ok else "tried, rejected"
        if ok:
            spec, ev = new, nev
            log("   now: " + describe(spec, ev)); log("   train: " + fmt_set(ev["sets"]["train"])); log("   val:   " + fmt_set(ev["sets"]["val"]))
    # ---------------------------------------------------------------- final report (test poke 4 is used only here)
    sets = {"train": (1, 2), "val": (3,), "test": (4,)}; base = dict(sim=dict(START), relax=0)
    structs = [("start (E only)", base), ("agent final", spec)]
    cE = dict(sim=dict(START), relax=0); pr.ensure([dict(cE["sim"], nu=v) for v in PI.GRIDS["nu"]], (1, 2, 3))
    rows = [(v, pr.evaluate(dict(sim=dict(cE["sim"], nu=v), relax=0))["sets"]["train"]["J"]) for v in PI.GRIDS["nu"]]
    vbest = min(rows, key=lambda r: r[1])[0]; structs.insert(1, ("E and nu free (EMPM set)", dict(sim=dict(cE["sim"], nu=vbest), relax=0)))
    log("=== final report; E-and-nu structure: nu sweep on the start structure " + "; ".join(f"{v:g} -> J_train {j:.2f}" for v, j in rows))
    res = dict(history=hist, sweeps=sweeps, final_spec=spec, structures={}); save = {}
    for name, s in structs:
        e = pr.evaluate(s, sets=sets); iou = {k: (pr.iou(s["sim"], Q) if a.mesh_dir else float("nan")) for k, Q in sets.items()}
        log(f"{name}: " + describe(s, e))
        for k in sets:
            log(f"   {k:5s}: " + fmt_set(e["sets"][k]) + f" | IoU {iou[k]:.1f} % | peak error {e['sets'][k]['peak_err_pct']} %")
        res["structures"][name] = dict(spec=s, E=e["E"], E_inf=e["E_inf"], terms=e["terms"], rng=e["rng"], sets=e["sets"], iou=iou)
        tag = re.sub(r"[^a-z]+", "_", name.lower()).strip("_"); save[tag + "_Fp"] = e["Fp"].astype(np.float32); save[tag + "_Fe"] = e["Fe"].astype(np.float32); save["Fm"] = e["Fm"].astype(np.float32)
    save["runs"] = np.array(pr.runs); save["tipz"] = pr.tk["tip"][:, 2]
    np.savez_compressed(a.out + "/final.npz", **save)
    json.dump(res, open(a.out + "/result.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    log("saved " + a.out + "/result.json and final.npz")


if __name__ == "__main__":
    main()
