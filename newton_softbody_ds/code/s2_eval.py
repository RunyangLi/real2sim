"""Stage 2 metrics. usage: python s2_eval.py  -> logs/s2/eval.json (+ prints table)"""
import os, glob, json, re, numpy as np
from scipy.spatial import cKDTree
from common import ROOT, lame
D = f"{ROOT}/logs/s2"


def load(tag):
    fn = f"{D}/{tag}.npz"
    return dict(np.load(fn, allow_pickle=True)) if os.path.exists(fn) else None


def uni_metrics(z):
    X, F, combos, V = z["X"], z["F"], z["combos"], z["V"]
    A = V[:, 2].max() - V[:, 2].min(); top = V[:, 2] > V[:, 2].max() - 1e-6; bot = V[:, 2] < V[:, 2].min() + 1e-6
    out = []
    for w, (E, nu) in enumerate(combos):
        mu, lam = lame(E, nu); lp = lam + mu; al = 1 + mu / lp
        l1 = (X[w][1:, top, 2].mean(1) - X[w][1:, bot, 2].mean(1)) / A
        Fs = -F[3::4, w, 1, 2][:len(l1)]          # plate force magnitude (compression positive)
        Ft = F[3::4, w, 0, 2][:len(l1)]           # table force on soft (up, positive)
        J = al - mu / (lp * l1); P11 = mu * (l1 - J / l1 ** 2); Fa = -P11 * A * A
        strain = 1 - l1; sel = (strain >= 0.05) & (strain <= 0.25); sel2 = (strain >= 0.02) & (strain <= 0.25)
        rel = np.abs(Fs - Fa) / np.abs(Fa)
        out.append(dict(E=float(E), nu=float(nu), err_max_5_25=float(rel[sel].max()) if sel.any() else None,
                        err_max_2_25=float(rel[sel2].max()) if sel2.any() else None, err_mean_5_25=float(rel[sel].mean()) if sel.any() else None,
                        plate_vs_table=float(np.abs(Fs[sel] - Ft[sel]).max() / np.abs(Fa[sel]).max()) if sel.any() else None,
                        max_strain=float(strain.max())))
    return out


def balance_metrics(z, gravity=True):
    res, F = z["res"], z["F"]; out = []
    if not gravity:  # uni case runs with g = 0: recompute without the weight term
        res = np.diff(z["P"], axis=0) * 120 - (F[:, :, 0] + F[:, :, 1])
    for w in range(F.shape[1]):
        mag = np.linalg.norm(F[:, w, 0], axis=1) + np.linalg.norm(F[:, w, 1], axis=1)
        act = mag > 0.01 * max(mag.max(), 1e-9)
        r = np.linalg.norm(res[:, w], axis=1)
        out.append(float(r[act].mean() / mag[act].mean()) if act.any() else 0.0)
    return out


def kabsch_def(X, X0):
    """non-rigid part: X aligned to X0 by best rigid fit, minus X0"""
    c = X.mean(0); c0 = X0.mean(0); H = (X0 - c0).T @ (X - c); U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)); Dm = np.diag([1, 1, d]); R = Vt.T @ Dm @ U.T
    return (X - c) @ R - (X0 - c0)


def interp_weights(Vc, Vf, Tf):
    """barycentric weights of coarse rest vertices inside the fine rest tet mesh"""
    cen = Vf[Tf].mean(1); tree = cKDTree(cen); _, cand = tree.query(Vc, k=24)
    best_t = np.zeros(len(Vc), int); best_b = np.zeros((len(Vc), 4)); best_s = -np.inf * np.ones(len(Vc))
    for j in range(cand.shape[1]):
        t = cand[:, j]; P = Vf[Tf[t]]; M = np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]], 2)
        l = np.linalg.solve(M, (Vc - P[:, 0])[..., None])[..., 0]; b = np.concatenate([1 - l.sum(1, keepdims=True), l], 1)
        s = b.min(1); upd = s > best_s; best_s[upd] = s[upd]; best_t[upd] = t[upd]; best_b[upd] = b[upd]
    return Tf[best_t], best_b


def compare(zA, zB, case):
    """zB is the reference (refined). Returns per-world metrics."""
    XA, XB = zA["X"], zB["X"]; L = float(np.ptp(zA["V"], 0).max())
    same_mesh = XA.shape[2] == XB.shape[2]
    if not same_mesh:
        idx, bw = interp_weights(zA["V"], zB["V"], zB["T_"])
        XB = np.einsum("wfvkc,vk->wfvc", XB[:, :, idx], bw)
    n = min(XA.shape[1], XB.shape[1]); XA, XB = XA[:, :n], XB[:, :n]
    out = []
    for w in range(XA.shape[0]):
        dx = np.sqrt(((XA[w] - XB[w]) ** 2).sum(-1).mean(-1))
        disp = np.sqrt(((XB[w] - XB[w][0]) ** 2).sum(-1).mean(-1))
        role = 1 if case == "poke" else 0
        FA = zA["F"][:, w, role]; FB = zB["F"][:, w, role]; m = min(len(FA), len(FB))
        eF = float(np.sqrt(((FA[:m] - FB[:m]) ** 2).sum(-1).mean()) / max(np.linalg.norm(FB[:m], axis=1).max(), np.linalg.norm(FA[:m], axis=1).max(), 1e-3))
        r = dict(eF=eF)
        diff = np.sqrt(((XA[w] - XB[w]) ** 2).sum(-1).mean(-1))          # RMS over vertices, per frame
        if case == "drop":
            r["e_x"] = float(diff.max() / L)                              # relative to the object size
            cA = XA[w].mean(1); cB = XB[w].mean(1); r["e_centroid"] = float(np.linalg.norm(cA - cB, axis=1).max() / L)
            zmin = XB[w][..., 2].min(1); hit = np.where(zmin < 0.003)[0]; fc = int(hit[0]) if len(hit) else n - 1
            for name, k in (("e_x_impact50ms", 3), ("e_x_impact100ms", 6), ("e_x_impact200ms", 12)):
                r[name] = float(diff[:min(n, fc + k + 1)].max() / L)
            r["first_contact_frame"] = fc
        else:
            peak = np.linalg.norm(XB[w] - XB[w][0], axis=-1).max()       # peak vertex displacement (indentation)
            r["e_x"] = float(diff.max() / max(peak, 1e-9))
        out.append(r)
    return out


if __name__ == "__main__":
    runs = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{D}/*_S*_I*_e*.npz"))
    res = dict(runs={}, comparisons={})
    for tag in runs:
        z = load(tag); case = tag.split("_")[0]
        r = dict(wall=float(z["wall"]), nan=bool(z["nan"]), balance=balance_metrics(z, gravity=(case != "uni")), combos=z["combos"].tolist())
        if case == "uni":
            r["uni"] = uni_metrics(z)
        res["runs"][tag] = r
    for tag in runs:
        mm = re.match(r"([a-z]+)_S(\d+)_I(\d+)_e([\d.]+)(.*)", tag); case, S, I, e, sfx = mm.group(1), int(mm.group(2)), int(mm.group(3)), float(mm.group(4)), mm.group(5)
        if case == "uni":
            continue
        for kind, ref in (("2S", f"{case}_S{2*S}_I{I}_e{e:g}{sfx}"), ("2I", f"{case}_S{S}_I{2*I}_e{e:g}{sfx}"), ("mesh", f"{case}_S{S}_I{I}_e{e/2:g}{sfx}"), ("mesh2S", f"{case}_S{2*S}_I{I}_e{e/2:g}{sfx}")):
            if ref in runs:
                res["comparisons"][f"{tag}|{kind}"] = compare(load(tag), load(ref), case)
    json.dump(res, open(f"{D}/eval.json", "w"), indent=1)
    for tag, r in res["runs"].items():
        print(tag, "wall", round(r["wall"], 1), "bal", [round(x, 4) for x in r["balance"]])
        if "uni" in r:
            print("   uni err_max(5-25%)", [(u["E"], u["nu"], None if u["err_max_5_25"] is None else round(u["err_max_5_25"], 4)) for u in r["uni"]])
    for k, v in res["comparisons"].items():
        print(k, "e_x", [round(x["e_x"], 4) for x in v], "eF", [round(x["eF"], 4) for x in v])
        if "e_x_impact100ms" in v[0]:
            print("   impact e_x 50/100/200ms", [(round(x["e_x_impact50ms"], 4), round(x["e_x_impact100ms"], 4), round(x["e_x_impact200ms"], 4)) for x in v])
