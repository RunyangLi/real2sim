"""Stage 2C.1 unit tests of the hyperfoam branch of s2_var.k_tets_v2 (beta = 0, one term). CPU or GPU.
    python s2_test.py [device] [mesh.npz]   -> s2_test.json
Single tet with Dm = I (P read back from the nodal forces: P = -f / vol), no relaxation. Free vibration on the dice mesh (no gravity, no floor)."""
import sys, json, numpy as np, warp as wp
import drop_sim as DS, s2_var as S2

wp.config.quiet = True
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"; mesh = sys.argv[2] if len(sys.argv) > 2 else "u9_local.npz"
MU = 28909.2; LMIN = 0.05
Xr = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]]); Tt = np.array([[0, 1, 2, 3]])
tet = DS.DropSim(Xr * 0.01, Tt, 1.0e-3, device=dev, tri=np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]))   # Dm = 0.01 I
g0, d0, c0 = S2.prony_arrays([], 1e-5, dev)


def P_of(F, a, mat=1):
    """First Piola stress and energy density of the kernel for the deformation gradient F."""
    x = wp.array((Xr * 0.01) @ np.asarray(F, float).T, dtype=wp.vec3d, device=dev); f = wp.zeros(4, dtype=wp.vec3d, device=dev); en = wp.zeros(4, dtype=wp.float64, device=dev)
    Sp = wp.zeros(1, dtype=wp.mat33d, device=dev); hs = wp.zeros((1, 1), dtype=wp.mat33d, device=dev)
    jr = wp.array([1e9], dtype=wp.float64, device=dev); js = wp.zeros(1, dtype=wp.int32, device=dev); jf = wp.array([1e9], dtype=wp.float64, device=dev); km = wp.zeros(1, dtype=wp.float64, device=dev)
    mu, lam = DS.lame(2 * MU * 1.1, 0.1)
    wp.launch(S2.k_tets_v2, dim=1, inputs=[x, tet.tets, tet.Dmi, tet.wvol, wp.float64(mu), wp.float64(lam + mu), wp.float64(1 + mu / (lam + mu)), 0, g0, d0, c0, Sp, hs, f, en, jr, js, jf, 0,
                                         mat, wp.float64(MU), wp.float64(a), wp.float64(LMIN), km], device=dev)
    vol = tet.vol[0]; fn = f.numpy(); H = np.c_[fn[1], fn[2], fn[3]]           # H = -vol P Dmi^T, Dmi = 100 I
    return -H / (vol * 100.0), float(en.numpy()[0]) / vol, float(km.numpy()[0])


def P_analytic(F, a):
    """Principal-stretch formula in numpy (eigen-decomposition of b = F F^T): P = sum_i tau_i n_i n_i^T F^-T."""
    b = F @ F.T; lam2, n = np.linalg.eigh(b); lam = np.sqrt(lam2); tau = (2 * MU / a) * (lam**a - 1.0)
    return (n * tau) @ n.T @ np.linalg.inv(F).T, float(sum((2 * MU / a**2) * (l**a - 1) - (2 * MU / a) * np.log(l) for l in lam))


out = {}
for a in (2.0, 8.0):
    blk = {}
    # (1) uniaxial compression, lateral faces free: lateral stretch s from P22 = 0 (bisection), nominal stress against P = (2mu/a)(l^(a-1) - 1/l)
    rows = []
    for lam in (0.9, 0.7, 0.5, 0.3, 0.2, 0.15, 0.1):
        lo, hi = 0.5, 2.0
        for _ in range(60):
            s = 0.5 * (lo + hi); p22 = P_of(np.diag([lam, s, s]), a)[0][1, 1]
            lo, hi = (s, hi) if p22 < 0 else (lo, s)
        P, w, _ = P_of(np.diag([lam, s, s]), a); Pa = (2 * MU / a) * (lam ** (a - 1) - 1.0 / lam)
        rows.append(dict(lam=lam, lateral_stretch=s, lateral_P_Pa=float(P[1, 1]), P11_Pa=float(P[0, 0]), P11_analytic_Pa=float(Pa), rel_err=float(abs(P[0, 0] - Pa) / abs(Pa))))
    blk["uniaxial"] = rows
    blk["uniaxial_pass"] = bool(all(r["rel_err"] < 5e-3 and abs(r["lateral_stretch"] - 1) < 1e-9 for r in rows))
    # (2) simple shear against the eigen-decomposition formula
    rows = []
    for gam in (0.1, 0.5, 1.0, 2.0):
        F = np.eye(3); F[0, 1] = gam; P, w, _ = P_of(F, a); Pa, wa = P_analytic(F, a)
        rows.append(dict(gamma=gam, P12_Pa=float(P[0, 1]), P12_analytic_Pa=float(Pa[0, 1]), max_abs_err_Pa=float(np.abs(P - Pa).max()), rel_err=float(np.abs(P - Pa).max() / np.abs(Pa).max()),
                         W_rel_err=float(abs(w - wa) / max(abs(wa), 1e-12))))
    blk["shear"] = rows; blk["shear_pass"] = bool(all(r["rel_err"] < 1e-6 and r["W_rel_err"] < 1e-6 for r in rows))
    # (3) rigid rotation invariance: P(QF) = Q P(F), W(QF) = W(F)
    rng = np.random.default_rng(1); rows = []
    for _ in range(5):
        F = np.eye(3) + 0.4 * rng.normal(size=(3, 3))
        if np.linalg.det(F) < 0.1:
            F[:, 0] *= -1
        q, _ = np.linalg.qr(rng.normal(size=(3, 3))); q *= np.sign(np.linalg.det(q))
        P1, w1, _ = P_of(F, a); P2, w2, _ = P_of(q @ F, a)
        rows.append(dict(rel_err_P=float(np.abs(P2 - q @ P1).max() / np.abs(P1).max()), rel_err_W=float(abs(w2 - w1) / abs(w1))))
    blk["rotation"] = rows; blk["rotation_pass"] = bool(all(r["rel_err_P"] < 1e-9 and r["rel_err_W"] < 1e-9 for r in rows))
    # (4) P = dW/dF by central differences (checks the SVD path, including repeated stretches)
    rows = []
    for F in (np.diag([0.6, 1.0, 1.0]), np.eye(3) + 0.3 * rng.normal(size=(3, 3)), np.diag([0.3, 0.3, 1.2])):
        P, w, _ = P_of(F, a); Pn = np.zeros((3, 3)); h = 1e-6
        for i in range(3):
            for j in range(3):
                E_ = np.zeros((3, 3)); E_[i, j] = h; Pn[i, j] = (P_of(F + E_, a)[1] - P_of(F - E_, a)[1]) / (2 * h)
        rows.append(float(np.abs(P - Pn).max() / np.abs(P).max()))
    blk["dWdF_rel_err"] = rows; blk["dWdF_pass"] = bool(max(rows) < 1e-5)
    # (5) inverted element: det F < 0 -> negative smallest stretch, restoring stress continues the extrapolated branch
    P, w, kt = P_of(np.diag([-0.05, 1.0, 1.0]), a); Pl, _, _ = P_of(np.diag([0.05, 1.0, 1.0]), a); Pz, _, _ = P_of(np.diag([1e-9, 1.0, 1.0]), a)
    blk["inverted"] = dict(P11_at_minus005=float(P[0, 0]), P11_at_005=float(Pl[0, 0]), P11_at_0=float(Pz[0, 0]), monotone=bool(P[0, 0] < Pz[0, 0] < Pl[0, 0]))
    blk["tangent_at_0.1"] = P_of(np.diag([0.1, 1, 1]), a)[2] / (2 * MU)
    out[f"alpha{int(a)}"] = blk
    print("alpha", a, {k: v for k, v in blk.items() if k.endswith("pass")}, "uniaxial max rel err %.2e" % max(r["rel_err"] for r in blk["uniaxial"]), flush=True)

# (6) free vibration on the dice mesh: no gravity, no floor, no relaxation; total energy psi + KE
M = np.load(mesh); ds = DS.DropSim(M["V"], M["T"], 0.140, device=dev, tri=M["tri"]); m = ds.masses()
Xc = M["V"] - ds.com; A = np.array([[0.0, 40.0, 0.0], [40.0, -60.0, 0.0], [0.0, 0.0, 30.0]])     # 1/s: shear and normal strain rates
fv = {}
for a in (2.0, 8.0):
    vel = Xc @ A.T
    r = S2.run_drop_v2(ds, 2 * MU, 0.0, [], 0.0, ds.com, np.eye(3), [0, 0, 0], [0, 0, 0], 13, z_floor=-10.0, kdrag=0.0, fps=60.0, dt=2.0e-5, gvec=(0.0, 0.0, 0.0),
                       v_nodes=vel, mat=1, hmu=MU, ha=a, hlmin=LMIN, diag=1)
    Et = r["e_el"] + r["e_kin"]; E0 = 0.5 * (m * (vel**2).sum(1)).sum()
    fv[f"alpha{int(a)}"] = dict(E0_J=float(E0), psi_max_J=float(r["e_el"].max()), max_rel_dev=float(np.abs(Et - Et[0]).max() / Et[0]), drift_rel=float((Et[-1] - Et[0]) / Et[0]),
                                dt=float(r["dt"]), steps=int(len(r["dts"])), dt_min=float(r["dts"].min()), J_min=float(r["jrun"].min()))
    print("free vibration", a, fv[f"alpha{int(a)}"], flush=True)
out["free_vibration"] = fv; out["free_vibration_pass"] = bool(all(v["max_rel_dev"] < 0.01 for v in fv.values()))
out["all_pass"] = bool(all(out[f"alpha{a}"][k] for a in (2, 8) for k in ("uniaxial_pass", "shear_pass", "rotation_pass", "dWdF_pass")) and out["free_vibration_pass"])
json.dump(out, open("s2_test.json", "w"), indent=1)
print("ALL PASS" if out["all_pass"] else "SOME TESTS FAILED")
