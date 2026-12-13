"""4B.3: undamped free vibration of a small separable-foam block (no gravity, no contact): elastic + kinetic energy over 4000 steps."""
import sys, json, numpy as np
sys.path[:0] = ["/home/claude/stage4", "/home/claude/stage3", "/home/claude/stage2"]
import warp as wp
wp.config.quiet = True
import s4_var as S4, drop_sim as DS
d = "cpu"; V, T, tri, info = DS.make_mesh(np.array([0.03, 0.03, 0.03]), 0.006, 0.009)
n, ne = len(V), len(T); Dm = np.stack([V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]], V[T[:, 3]] - V[T[:, 0]]], 2); vol = np.linalg.det(Dm) / 6
rho = 37.6; m = np.zeros(n); np.add.at(m, T.ravel(), np.repeat(rho * vol / 4, 4))
out = {}
for name, kw in (("sep_H1", dict(law=1, hmu=3000.0, ha=0.08, eta=1.0, dd=1.0)), ("hyperfoam", dict(law=0, hmu=36529.6, ha=12.5))):
    LA = S4.law_arrays(1, np.zeros(ne, np.int32), d, kw["law"], kw.get("eta", 0.0), kw.get("dd", 0.0), None, 1.0, 1.0, kw["hmu"], kw["ha"])
    x = wp.array(V, dtype=wp.vec3d, device=d); c = V.mean(0); v0 = 0.3 * np.c_[(V[:, 0] - c[0]) / 0.03, -(V[:, 1] - c[1]) / 0.03, np.zeros(n)]
    v = v0.copy(); f = wp.zeros(n, dtype=wp.vec3d, device=d); z = lambda s_, t_: wp.zeros(s_, dtype=t_, device=d)
    args = lambda re: [x, wp.array(T.astype(np.int32), dtype=wp.int32, device=d), wp.array(np.linalg.inv(Dm), dtype=wp.mat33d, device=d), wp.array(vol, dtype=wp.float64, device=d),
                       wp.float64(0), wp.float64(0), wp.float64(1), 0, z((ne, 1), wp.float64), z(1, wp.float64), z(1, wp.float64), z(ne, wp.mat33d), z((ne, 1), wp.mat33d), f,
                       wp.array(np.full(ne, 1e9), dtype=wp.float64, device=d), z(ne, wp.int32), wp.array(np.full(ne, 1e9), dtype=wp.float64, device=d), 0, 1,
                       wp.array(np.full(ne, kw["hmu"]), dtype=wp.float64, device=d), wp.array(np.full(ne, kw["ha"]), dtype=wp.float64, device=d), wp.float64(0.05),
                       z(1, wp.float64), z(ne, wp.float64), z(ne, wp.int32), erec, 0, re, LA["law"], LA["eta"], LA["dd"], LA["et"], LA["hh"], LA["hs"], LA["wmax"], LA["kap"]]
    dt = 2e-5; E = []
    for k in range(4001):
        erec = z((1, 1, 2), wp.float64); f.zero_(); wp.launch(S4.k_tets_v4, dim=ne, inputs=args(1 if k % 100 == 0 else 0), device=d)
        F = f.numpy()
        if k % 100 == 0:
            vh = v + 0.5 * dt * F / m[:, None]                                                         # velocity at the same time as positions (leapfrog half-step shift)
            E.append((float(erec.numpy()[0, 0, 0]), float(0.5 * (m * (vh ** 2).sum(1)).sum())))
        v = v + dt * F / m[:, None]; x = wp.array(x.numpy() + dt * v, dtype=wp.vec3d, device=d)
    E = np.array(E); tot = E.sum(1)
    out[name] = dict(E0_J=float(tot[0]), drift_rel=float((tot.max() - tot.min()) / tot[0]), el_max_J=float(E[:, 0].max()), nodes=n, tets=ne)
    print(name, out[name], flush=True)
json.dump(out, open("/home/claude/stage4/t4_energy.json", "w"), indent=1)
