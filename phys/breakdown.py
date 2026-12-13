"""Split J into its poke and drop parts on train / val / test for the agent's final structure and the best candidate of every
rejected edit of out/agent2 (cached poke replays; drop replays are re-run)."""
import json, numpy as np
import physid as PI
import drop_eval as DE

if __name__ == "__main__":
    out = "out/agent2"
    P = PI.Problem("takes/FoamDice_T1.npz", "takes/FoamDice_T1_frames.npz", "takes/FoamDice_T1_tracks.npz", None, out=out, workers=4)
    P.attach_drops(DE.DropProblem("takes/FoamDice_drops.npz", "takes/dice_mesh_d22.npz", "takes/drop_poses.npz", "takes/drop_flight.npz"),
                   {"train": (0,), "val": (1,), "test": (2,)}, 56)
    S = dict(PI.DEFAULT_SIM, fl=0.3, al=2.0)
    specs = {"agent final": S, "skin 3": dict(S, skin=3.0), "tip offset 16 mm": dict(S, delta=0.016), "nu 0": dict(S, nu=0.0), "stick friction 0.1": dict(S, mu=0.1)}
    sets = {"train": (1, 2), "val": (3,), "test": (4,)}; res = {}
    for name, sp in specs.items():
        e = P.evaluate(dict(sim=sp, relax=1), sets=sets)
        print("== %s: E %.1f kPa, long-term %.1f kPa, terms %s" % (name, e["E"] / 1e3, e["E_inf"] / 1e3, e["terms"]), flush=True)
        for k, s in e["sets"].items():
            d = s["drop"]
            print("   %-5s J %6.2f = pokes %6.2f + drop %d %6.2f | drop centre-height rms %5.1f mm, apex %+6.1f mm, surface %5.0f mm | force %.2f N, surface %.2f, track %.2f mm, peak %s" % (
                k, s["J"], s["J_poke"], d["ids"][0], s["J"] - s["J_poke"], d["rH"][0], d["apex"][0], d["rD"][0], s["rF"], s["rS"], s["rT"], s["peak_err_pct"]), flush=True)
        res[name] = dict(spec=sp, E=e["E"], E_inf=e["E_inf"], terms=e["terms"], sets=e["sets"])
    json.dump(res, open(out + "/breakdown.json", "w"), default=float)
    print("done", flush=True)
