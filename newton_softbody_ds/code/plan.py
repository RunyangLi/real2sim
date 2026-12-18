"""Deterministic dataset plan: shapes x interactions x material groups, splits, material sampling."""
import json, numpy as np, trimesh

E_RANGE = (2e3, 5e5); NU_MIN = 0.05; RHO_RANGE = (20.0, 1000.0)
MU_TABLE = (0.2, 0.8); MU_TOOL = (0.1, 0.6); TAU_DAMP = (1e-4, 1e-2)   # k_damp = E * tau  [Pa s]
HOLDOUT_E = (2.5e4, 5.0e4); HOLDOUT_NU = (0.25, 0.32)                  # test-1 box (train never samples inside)
HOLDOUT_AZ = (0.0, np.pi / 4)                                           # test-3 horizontal poke azimuth sector (object frame)
TARGETS = (2.0, 5.0, 10.0, 15.0); TARGET_TEST3 = 20.0
DROP_H = (0.25, 0.5, 1.0, 2.0)
POKE_FPS, DROP_FPS = 30, 60


def in_holdout(E, nu):
    return HOLDOUT_E[0] <= E <= HOLDOUT_E[1] and HOLDOUT_NU[0] <= nu <= HOLDOUT_NU[1]


def sample_material(rng, nu_max, rho_fixed=None, mode="train"):
    while True:
        if mode == "test1":
            E = float(np.exp(rng.uniform(*np.log(HOLDOUT_E)))); nu = float(rng.uniform(*HOLDOUT_NU))
        else:
            E = float(np.exp(rng.uniform(*np.log(E_RANGE)))); nu = float(rng.uniform(NU_MIN, nu_max))
            if in_holdout(E, nu):
                continue
        break
    rho = float(rng.uniform(0.9, 1.1) * rho_fixed) if rho_fixed else float(np.exp(rng.uniform(*np.log(RHO_RANGE))))
    tau = float(np.exp(rng.uniform(*np.log(TAU_DAMP))))
    return dict(E=E, nu=nu, rho=rho, k_damp=E * tau, mu_table=float(rng.uniform(*MU_TABLE)), mu_tool=float(rng.uniform(*MU_TOOL)))


def perturb(m, rng, nu_max):
    p = {}
    for k, v in m.items():
        f = 1 + rng.choice([-1, 1]) * rng.uniform(0.01, 0.05); p[k] = v * f
    p["nu"] = min(p["nu"], nu_max); p["E"] = float(np.clip(p["E"], *E_RANGE))
    return p


def material_group(rng, n, nu_max, rho_fixed=None, mode="train", n_perturbed=4):
    base = [sample_material(rng, nu_max, rho_fixed, mode) for _ in range(n - n_perturbed)]
    src = rng.choice(len(base), n_perturbed, replace=False)
    mats = base + [dict(perturb(base[i], rng, nu_max), perturbed_from=int(i)) for i in src]
    for i, m in enumerate(mats):
        m.setdefault("perturbed_from", -1)
    return mats


def median_material(mats):
    keys = ["E", "nu", "rho", "k_damp", "mu_table", "mu_tool"]
    return {k: float(np.median([m[k] for m in mats])) for k in keys}
