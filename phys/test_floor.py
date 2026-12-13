"""Pinned base against a body resting on the table (contact + friction): poke replays of FoamDice T1 with the agent's final settings."""
import sys, json, numpy as np
import physid as PI

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "out/agent1"
    P = PI.Problem("takes/FoamDice_T1.npz", "takes/FoamDice_T1_frames.npz", tracks="takes/FoamDice_T1_tracks.npz", out=out, workers=4)
    base = dict(PI.DEFAULT_SIM, delta=0.016)
    specs = {"pinned": dict(base), "table mu 0.15": dict(base, fl=0.15), "table mu 0.3": dict(base, fl=0.3), "table mu 0.5": dict(base, fl=0.5)}
    P.ensure(list(specs.values()), (1, 2, 3, 4)); res = {}
    for name, sp in specs.items():
        r = P.evaluate(dict(sim=sp, relax=1), fit=(1, 2), sets={"train": (1, 2), "val": (3,), "test": (4,)})
        print("== %s: E_inst %.1f kPa, long-term %.1f kPa, terms %s" % (name, r["E"] / 1e3, r["E_inf"] / 1e3, r["terms"]))
        for k, s in r["sets"].items():
            print("   %-5s J %.2f  force rms %.2f N  dist %.2f mm (rms %.2f)  track %.2f mm of %.2f observed  gap near %.1f far %.1f mm  peak err %s  min vol ratio %.2f" % (
                k, s["J"], s["rF"], s["dist"], s["rS"], s["track"], s["obs_motion"], s["gap_near"], s["gap_far"], s["peak_err_pct"], s["minJ"]))
        sh = []
        for p in (1, 2, 3, 4):
            d = np.load(P.path(sp, p)); X = d["X"].astype(float); i0, i1 = P.runs[p - 1]; kd = int(np.argmin(P.tk["tip"][i0 : i1 + 1, 2]))
            lo = X[kd].min(0) - X[0].min(0); hi = X[kd].max(0) - X[0].max(0); bot = X[0][:, 2] < 0.003
            sh.append(dict(poke=p, xmin=1e3 * lo[0], xmax=1e3 * hi[0], ymin=1e3 * lo[1], ymax=1e3 * hi[1], base_shift=(1e3 * (X[kd][bot] - X[0][bot]).mean(0)).round(2).tolist(),
                           base_lift_max=float(1e3 * (X[kd][bot, 2] - X[0][bot, 2]).max()), Fe_peak=d["Fe"][:, 2].max().item(), Fh_at_peak=(d["Fe"][int(np.argmax(d["Fe"][:, 2]))][:2]).round(2).tolist(),
                           sec=float(d["sec"])))
            print("   poke %d deepest: outline shift x min %+.1f max %+.1f, y min %+.1f max %+.1f mm; base mean shift %s mm, max base lift %.1f mm; elastic peak %.1f N, horizontal at peak %s N; %.0f s" % (
                p, sh[-1]["xmin"], sh[-1]["xmax"], sh[-1]["ymin"], sh[-1]["ymax"], sh[-1]["base_shift"], sh[-1]["base_lift_max"], sh[-1]["Fe_peak"], sh[-1]["Fh_at_peak"], sh[-1]["sec"]))
        res[name] = dict(E=r["E"], E_inf=r["E_inf"], terms=r["terms"], sets=r["sets"], shift=sh)
        np.savez(out + "/floor_" + name.replace(" ", "_") + ".npz", Fe=r["Fe"], Fm=r["Fm"], Fp=r["Fp"])
    json.dump(res, open(out + "/test_floor.json", "w"), default=float)
    print("done")
