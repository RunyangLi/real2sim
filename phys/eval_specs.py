"""Evaluate poke-replay settings on FoamDice T1.   python eval_specs.py OUT TAG 'name=key:val,key:val;name2=...'   (keys of physid.DEFAULT_SIM)
Prints force / surface / tracking errors on pokes 1-2 (fit), 3, 4 and the lower-body shift and tilt at the deepest frame against the dataset."""
import sys, json, numpy as np
import physid as PI
import drop_data as DD

if __name__ == "__main__":
    out, tag = sys.argv[1], sys.argv[2]; specs = {}
    for item in sys.argv[3].split(";"):
        name, kv = item.split("="); specs[name] = dict(PI.DEFAULT_SIM, **{k: float(v) for k, v in (s.split(":") for s in kv.split(",") if s)})
    P = PI.Problem("takes/FoamDice_T1.npz", "takes/FoamDice_T1_frames.npz", tracks="takes/FoamDice_T1_tracks.npz", out=out, workers=4)
    print("body position before each poke relative to frame 0 [mm]:", np.round(1e3 * P.off[:, :2], 1).tolist(), " yaw change [deg]:", np.round(P.yaw, 2).tolist())
    RC = np.load("out/rock_check.npz"); H, RAD = RC["H"], float(RC["RAD"]); runs = P.runs; R0 = RC["R"][0]
    k = int(np.argmax(np.abs(R0[2]))); sg = np.sign(R0[2, k]); kds = [a + int(np.argmin(P.tk["tip"][a : b + 1, 2])) for a, b in runs]
    pre = [np.median(RC["t"][max(a - 3, 0) : max(a, 1)], axis=0) for a, b in runs]
    print("dataset     : " + "; ".join("poke %d shift (%.1f, %.1f) mm tilt %.1f deg" % (p + 1, *(1e3 * (RC["t"][kd] - pre[p])[:2]), RC["tilt"][kd]) for p, kd in enumerate(kds)))
    P.ensure(list(specs.values()), (1, 2, 3, 4)); res = {}
    for name, sp in specs.items():
        r = P.evaluate(dict(sim=sp, relax=1), fit=(1, 2), sets={"train": (1, 2), "val": (3,), "test": (4,)}); line = []; sh = []
        for p in (1, 2, 3, 4):
            d = np.load(P.path(sp, p)); X = d["X"].astype(float); a, b = runs[p - 1]; kd = kds[p - 1] - a
            pose = [DD.fit_pose((lambda S: S[S[:, 2] < 0.075])(P.samples(X[j])), H, RAD, R0, pre[p - 1]) for j in (0, kd)]
            c = 1e3 * (pose[1][1] - pose[0][1]); tl = float(np.degrees(np.arccos(np.clip((pose[1][0][:, k] * sg)[2], -1, 1))))
            bot = X[0][:, 2] < 0.003; bs = 1e3 * (X[kd][bot] - X[0][bot]).mean(0); end = 1e3 * (X[-1][bot] - X[0][bot]).mean(0)
            line.append("poke %d shift (%.1f, %.1f) tilt %.1f [base (%.1f, %.1f) lift %.1f end (%.1f, %.1f)]" % (p, c[0], c[1], tl, bs[0], bs[1], 1e3 * (X[kd][bot, 2] - X[0][bot, 2]).max(), end[0], end[1]))
            sh.append(dict(poke=p, shift=c.tolist(), tilt=tl, base=bs.tolist(), end=end.tolist(), sec=float(d["sec"])))
        print("%-12s: " % name + "; ".join(line))
        print("              E_inst %.1f kPa, long-term %.1f, terms %s | " % (r["E"] / 1e3, r["E_inf"] / 1e3, r["terms"]) + " | ".join(
            "%s J %.2f F %.2f N dist %.2f track %.2f/%.2f mm gap %.1f/%.1f peak %s" % (kk, s["J"], s["rF"], s["dist"], s["track"], s["obs_motion"], s["gap_near"], s["gap_far"], s["peak_err_pct"])
            for kk, s in r["sets"].items()))
        res[name] = dict(spec=sp, E=r["E"], E_inf=r["E_inf"], terms=r["terms"], sets=r["sets"], shift=sh)
        np.savez(out + "/eval_%s_%s.npz" % (tag, name), Fe=r["Fe"], Fm=r["Fm"], Fp=r["Fp"], runs=np.array(runs), tipz=P.tk["tip"][:, 2])
    json.dump(res, open(out + "/eval_%s.json" % tag, "w"), default=float)
    print("done")
