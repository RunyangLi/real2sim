"""Unit checks of vr.py: element force vs energy, exact tangent vs FD, contact/friction tangents, S vjp."""
import numpy as np, vr
rng = np.random.default_rng(1)
V, T, tri = vr.cube_mesh(2, 0.04); G = vr.geom(V, T, tri, 0.01); n = len(V); ne = len(T); print("nodes", n, "tets", ne, "vol", G["vol"].sum())
mat = dict(eta=1.0, dd=1.0, rt=1.0, lmin=0.05, tau=0.003, sp=6379.79, ep=0.04, H=0.6, s=4.0, g1=0.4); h = 1 / 240.
def state(scale, seed):
    r = np.random.default_rng(seed); x = V * np.array([1, 1, 1 - scale]) + scale * 0.1 * 0.02 * r.normal(size=V.shape); return x
for scale in (0.0, 0.05, 0.3, 0.6, 0.97):
    x = state(scale, 2); RJ = np.random.default_rng(5).uniform(0.2, 1.0, ne); B = 200.0 * rng.normal(size=(ne, 3, 3)); B = B + np.swapaxes(B, 1, 2)
    E0 = vr.elem(x, G, mat, np.zeros((ne, 3, 3)), np.zeros(ne), h, RJ); Wm = E0["W"] * rng.uniform(0.5, 3.0, ne) + 1e-3
    E = vr.elem(x, G, mat, B, Wm, h, RJ); f = vr.f_el(E, G); K = vr.K_el(E, G).toarray()
    # energy gradient check on the virgin path (kappa = 1, B = 0, no Prony): f = -dPsi/dx
    en = lambda xx: (G["vol"] * vr.elem(xx, G, dict(mat, g1=0.0), np.zeros((ne, 3, 3)), np.zeros(ne), h, RJ)["W"]).sum()
    f0 = vr.f_el(vr.elem(x, G, dict(mat, g1=0.0), np.zeros((ne, 3, 3)), np.zeros(ne), h, RJ), G); eps = 1e-7; gfd = np.zeros((n, 3))
    for i in range(n):
        for c in range(3):
            xp = x.copy(); xp[i, c] += eps; xm = x.copy(); xm[i, c] -= eps; gfd[i, c] = (en(xp) - en(xm)) / (2 * eps)
    e_en = np.abs(f0 + gfd).max() / (np.abs(gfd).max() + 1e-30)
    Kfd = np.zeros((3 * n, 3 * n))
    for j in range(3 * n):
        xp = x.copy().ravel(); xp[j] += eps; xm = x.copy().ravel(); xm[j] -= eps
        Kfd[:, j] = -(vr.f_el(vr.elem(xp.reshape(n, 3), G, mat, B, Wm, h, RJ), G) - vr.f_el(vr.elem(xm.reshape(n, 3), G, mat, B, Wm, h, RJ), G)).ravel() / (2 * eps)
    e_K = np.abs(K - Kfd).max() / np.abs(Kfd).max()
    # S vjp
    beta = rng.normal(size=(ne, 3, 3)); GS, sW = vr.S_vjp(E, beta); gS = vr.scat(G, GS); phi = lambda xx, wm: (beta * vr.elem(xx, G, mat, B, wm, h, RJ)["S"]).sum(); gSfd = np.zeros((n, 3))
    for i in range(n):
        for c in range(3):
            xp = x.copy(); xp[i, c] += eps; xm = x.copy(); xm[i, c] -= eps; gSfd[i, c] = (phi(xp, Wm) - phi(xm, Wm)) / (2 * eps)
    e_S = np.abs(gS - gSfd).max() / np.abs(gSfd).max()
    sWfd = np.array([(phi(x, Wm + 1e-6 * Wm * (np.arange(ne) == e)) - phi(x, Wm - 1e-6 * Wm * (np.arange(ne) == e))) / (2e-6 * Wm[e]) for e in range(ne)])
    e_SW = np.abs(sW - sWfd).max() / (np.abs(sWfd).max() + 1e-30)
    print(f"scale {scale}: Jmin {E['J'].min():.3f} smin {E['s'].min():.3f} load {E['load'].mean():.2f} | energy-grad {e_en:.2e} K {e_K:.2e} asym {np.abs(K-K.T).max()/np.abs(K).max():.1e} S_vjp {e_S:.2e} S_Wm {e_SW:.2e}")
# contact / friction tangents
cp = dict(kA=1.2e8, rad=0.010, length=0.19, mu_s=0.5, mu_f=0.3, eps_v=1e-3, zf=-0.0195)
x = V + 1e-4 * rng.normal(size=V.shape); tip = np.array([0.004, 0.003, 0.0185]); ax = np.array([0.1, -0.05, 1.0]); ax /= np.linalg.norm(ax)
f, K, fs, Ks, lag = vr.contact(x, G, cp, tip, ax); print("floor", lag["af"].sum(), "end", lag["end"].sum(), "side", ((np.abs(fs).sum(1) > 0) & ~lag["end"]).sum())
eps = 1e-8; err = 0
for i in range(n):
    for c in range(3):
        xp = x.copy(); xp[i, c] += eps; xm = x.copy(); xm[i, c] -= eps
        d = -(vr.contact(xp, G, cp, tip, ax)[0] - vr.contact(xm, G, cp, tip, ax)[0])[i] / (2 * eps); err = max(err, np.abs(d - K[i][:, c]).max())
print("contact K err", err / np.abs(K).max())
for mag in (2e-7, 5e-5):
    x1 = x - mag * rng.normal(size=V.shape); vs = np.array([0.01, 0.0, -0.02]); lag1 = vr.contact(x1, G, cp, tip, ax)[4]
    ff, Kf, K1f, fe, Ke, K1e = vr.friction(x, x1, lag1, cp, vs, h); err = err1 = 0
    for i in range(n):
        for c in range(3):
            xp = x.copy(); xp[i, c] += eps * 0.01; xm = x.copy(); xm[i, c] -= eps * 0.01
            d = -(vr.friction(xp, x1, lag1, cp, vs, h)[0] - vr.friction(xm, x1, lag1, cp, vs, h)[0])[i] / (2 * eps * 0.01); err = max(err, np.abs(d - Kf[i][:, c]).max())
            xp = x1.copy(); xp[i, c] += eps * 0.01; xm = x1.copy(); xm[i, c] -= eps * 0.01
            d = -(vr.friction(x, xp, vr.contact(xp, G, cp, tip, ax)[4], cp, vs, h)[0] - vr.friction(x, xm, vr.contact(xm, G, cp, tip, ax)[4], cp, vs, h)[0])[i] / (2 * eps * 0.01)
            err1 = max(err1, np.abs(d - K1f[i][:, c]).max())
    print(f"friction mag {mag}: |f| {np.abs(ff).max():.3e} K err {err/np.abs(Kf).max():.2e} K1 err {err1/np.abs(K1f).max():.2e} sym {np.abs(Kf-np.swapaxes(Kf,1,2)).max():.1e}")
