"""Table friction scan for the poke replays (body resting on the table), with the same lower-body pose measurement as rock_check.py
applied to the simulated surface.   python test_floor2.py OUT fl1,fl2,... [delta_mm] [mu_stick]"""
import sys, json, numpy as np
import physid as PI
import drop_data as DD

if __name__ == "__main__":
    out = sys.argv[1]; fls = [float(v) for v in sys.argv[2].split(",")]
    delta = float(sys.argv[3]) * 1e-3 if len(sys.argv) > 3 else 0.016; mu = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    P = PI.Problem("takes/FoamDice_T1.npz", "takes/FoamDice_T1_frames.npz", tracks="takes/FoamDice_T1_tracks.npz", out=out, workers=4)
    RC = np.load("out/rock_check.npz"); H, RAD = RC["H"], float(RC["RAD"]); runs = P.runs
    rest = [j for j in range(P.n) if all(not (a - 2 <= j <= b + 2) for a, b in runs)]
    t0 = np.median(RC["t"][rest], axis=0); up0 = np.median(RC["up"][rest], axis=0); R0 = RC["R"][0]
    k = int(np.argmax(np.abs(R0[2]))); sg = np.sign(R0[2, k])
    base = dict(PI.DEFAULT_SIM, delta=delta, mu=mu)
    specs = {("pinned" if f < 0 else "table mu %g" % f): dict(base, fl=f) for f in fls}
    P.ensure(list(specs.values()), (1, 2, 3, 4)); res = {}
    print("dataset   : " + "; ".join("poke %d shift (%.1f, %.1f) mm tilt %.1f deg" % (p + 1, *(1e3 * (RC["t"][a + int(np.argmin(P.tk["tip"][a : b + 1, 2]))] - t0)[:2]),
                                                                                     RC["tilt"][a + int(np.argmin(P.tk["tip"][a : b + 1, 2]))]) for p, (a, b) in enumerate(runs)))
    for name, sp in specs.items():
        r = P.evaluate(dict(sim=sp, relax=1), fit=(1, 2), sets={"train": (1, 2), "val": (3,), "test": (4,)}); line = []; sh = []
        for p in (1, 2, 3, 4):
            d = np.load(P.path(sp, p)); X = d["X"].astype(float); a, b = runs[p - 1]; kd = int(np.argmin(P.tk["tip"][a : b + 1, 2]))
            pose = []
            for j in (0, kd):
                S = P.samples(X[j]); S = S[S[:, 2] < 0.075]; pose.append(DD.fit_pose(S, H, RAD, R0, t0))
            c = 1e3 * (pose[1][1] - pose[0][1]); u1 = pose[1][0][:, k] * sg; tl = float(np.degrees(np.arccos(np.clip(u1[2], -1, 1))))
            bot = X[0][:, 2] < 0.003; bs = 1e3 * (X[kd][bot] - X[0][bot]).mean(0)
            end = 1e3 * (X[-1][bot] - X[0][bot]).mean(0)
            line.append("poke %d shift (%.1f, %.1f) mm tilt %.1f deg [base slid (%.1f, %.1f), lift %.1f, after poke (%.1f, %.1f)]" % (p, c[0], c[1], tl, bs[0], bs[1],
                        1e3 * (X[kd][bot, 2] - X[0][bot, 2]).max(), end[0], end[1]))
            sh.append(dict(poke=p, shift=c.tolist(), tilt=tl, base=bs.tolist(), end=end.tolist(), Fh=d["Fe"][int(np.argmax(d["Fe"][:, 2]))].tolist(), sec=float(d["sec"])))
        print("%-10s: " % name + "; ".join(line))
        print("            E_inst %.1f kPa, long-term %.1f, terms %s | " % (r["E"] / 1e3, r["E_inf"] / 1e3, r["terms"]) + " | ".join(
            "%s J %.2f F %.2f N dist %.2f track %.2f/%.2f mm gap %.1f/%.1f peak %s" % (kk, s["J"], s["rF"], s["dist"], s["track"], s["obs_motion"], s["gap_near"], s["gap_far"], s["peak_err_pct"])
            for kk, s in r["sets"].items()))
        res[name] = dict(E=r["E"], E_inf=r["E_inf"], terms=r["terms"], sets=r["sets"], shift=sh)
        np.savez(out + "/floor2_" + name.replace(" ", "_") + ".npz", Fe=r["Fe"], Fm=r["Fm"], Fp=r["Fp"])
    json.dump(res, open(out + "/test_floor2_%s.json" % sys.argv[2].replace(",", "_"), "w"), default=float)
    print("done")
