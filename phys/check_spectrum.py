"""One relaxation time against a broad spectrum (3 ms, 30 ms, 0.3 s), both fitted on pokes 1-2 + drop 1; J split into poke and drop parts."""
import sys, json, numpy as np
import physid as PI
import drop_eval as DE

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "out/agent2"
    P = PI.Problem("takes/FoamDice_T1.npz", "takes/FoamDice_T1_frames.npz", "takes/FoamDice_T1_tracks.npz", None, out=out, workers=4)
    P.attach_drops(DE.DropProblem("takes/FoamDice_drops.npz", "takes/dice_mesh_d22.npz", "takes/drop_poses.npz", "takes/drop_flight.npz"),
                   {"train": (0,), "val": (1,), "test": (2,)}, 56)
    S = dict(PI.DEFAULT_SIM, fl=0.3, al=2.0); sets = {"train": (1, 2), "val": (3,), "test": (4,)}; res = {}
    for name, relax in (("one relaxation time", 1), ("broad spectrum", 3)):
        e = P.evaluate(dict(sim=S, relax=relax), sets=sets)
        print("== %s: E %.1f kPa, long-term %.1f kPa, terms %s, near-optimal %s" % (name, e["E"] / 1e3, e["E_inf"] / 1e3, e["terms"],
              {k: np.round(v, 3).tolist() for k, v in e["rng"].items()}), flush=True)
        for k, s in e["sets"].items():
            d = s["drop"]
            print("   %-5s J %6.2f = pokes %6.2f + drop %d %6.2f | drop centre-height rms %5.1f mm, apex %+6.1f mm, surface %5.0f mm | force %.2f N, peak %s" % (
                k, s["J"], s["J_poke"], d["ids"][0], s["J"] - s["J_poke"], d["rH"][0], d["apex"][0], d["rD"][0], s["rF"], s["peak_err_pct"]), flush=True)
        res[name] = dict(E=e["E"], E_inf=e["E_inf"], terms=e["terms"], rng=e["rng"], sets=e["sets"])
    json.dump(res, open(out + "/check_spectrum.json", "w"), default=float)
    print("done", flush=True)
