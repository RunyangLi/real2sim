"""Deterministic dataset plan -> ROOT/plan.json (groups with their materials) and ROOT/splits.json.
usage: python make_plan.py [nu_max]"""
import os, sys, json, hashlib, numpy as np
from common import ROOT
import plan as PL

NU_MAX = float(sys.argv[1]) if len(sys.argv) > 1 else 0.45
N_TRAIN, N_PERT, N_TEST1, N_SMALL = 32, 4, 4, 8


def seed_of(*keys):
    return int(hashlib.sha256("/".join(map(str, keys)).encode()).hexdigest()[:8], 16)


def interactions(kind):
    if kind == "sphere":   # spheres: vertical pokes + drops only
        return [(f"v{i:02d}", "poke_v") for i in range(12)] + [(f"d{i}", "drop") for i in range(4)]
    return [(f"h{i}", "poke_h") for i in range(8)] + [(f"v{i:02d}", "poke_v") for i in range(4)] + [(f"d{i}", "drop") for i in range(4)]


def test3_interactions(kind):
    if kind == "sphere":
        return [(f"t3v{i}", "poke_v") for i in range(4)]
    return [(f"t3h{i}", "poke_h") for i in range(3)] + [("t3v0", "poke_v")]


def tag(mats, split, start=0):
    for i, m in enumerate(mats):
        m["slot"] = start + i; m["split"] = split
    return mats


def main():
    S = json.load(open(f"{ROOT}/shapes/shapes_summary.json"))
    groups = []
    for sid, info in S.items():
        rho = info.get("density_kgm3"); kind = info["kind"]; grp = info["group"]
        if grp in ("A", "B"):
            for iid, ik in interactions(kind):
                rng = np.random.default_rng(seed_of("mat", "train", sid, iid))
                mats = tag(PL.material_group(rng, N_TRAIN, NU_MAX, rho, "train", N_PERT), "train")
                mats += tag([PL.sample_material(rng, NU_MAX, rho, "test1") | {"perturbed_from": -1} for _ in range(N_TEST1)], "test1", N_TRAIN)
                groups.append(dict(split="train", shape=sid, shape_kind=kind, interaction=iid, kind=ik, materials=mats))
            for iid, ik in test3_interactions(kind):
                rng = np.random.default_rng(seed_of("mat", "test3", sid, iid))
                mats = tag([PL.sample_material(rng, NU_MAX, rho, "train") | {"perturbed_from": -1} for _ in range(N_SMALL)], "test3")
                groups.append(dict(split="test3", shape=sid, shape_kind=kind, interaction=iid, kind=ik, materials=mats))
        if grp == "B":
            for iid, ik in interactions(kind):
                rng = np.random.default_rng(seed_of("mat", "test4", sid, iid))
                mats = tag([PL.sample_material(rng, NU_MAX, rho, "train") | {"perturbed_from": -1} for _ in range(N_SMALL)], "test4")
                groups.append(dict(split="test4", shape=sid, shape_kind=kind, interaction=iid + "_id", kind=ik, materials=mats))
        if grp == "C":
            for iid, ik in interactions(kind):
                rng = np.random.default_rng(seed_of("mat", "test2", sid, iid))
                mats = tag([PL.sample_material(rng, NU_MAX, rho, "train") | {"perturbed_from": -1} for _ in range(N_SMALL)], "test2")
                groups.append(dict(split="test2", shape=sid, shape_kind=kind, interaction=iid, kind=ik, materials=mats))
    for g in groups:
        g["id"] = f"{g['split']}/{g['shape']}/{g['interaction']}"
    json.dump(dict(nu_max=NU_MAX, holdout_E=PL.HOLDOUT_E, holdout_nu=PL.HOLDOUT_NU, holdout_az=PL.HOLDOUT_AZ, groups=groups),
              open(f"{ROOT}/plan.json", "w"), indent=0)
    cnt = {}
    for g in groups:
        for m in g["materials"]:
            cnt[m["split"]] = cnt.get(m["split"], 0) + 1
    print(len(groups), "groups;", cnt)


if __name__ == "__main__":
    main()
