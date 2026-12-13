"""Supplementary diagnostic (outside the pre-registered items): state of the particles under the stick after poke 1 of T1 has been withdrawn.
    python mpm_diag.py NAME H_MM [DIP] [NRUN]   runs mpm_take.run_take(NAME, 1, h, n_run=NRUN) (default: up to 6 frames after poke 1), then writes out/diag_NAME.json:
                                              residual dent of the top surface under the stick, and det F / principal stretches by depth under the stick footprint.
DIP = 0 switches off the first-order moment of the contact force (the first version of contact B) for comparison; the solver file is not changed.
"""
import sys, json, numpy as np
import mpm_core as M, mpm_take as T

name = sys.argv[1]; h = 1e-3 * float(sys.argv[2]); DIP = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0; NRUN = int(sys.argv[4]) if len(sys.argv) > 4 else 32
SIMS = []; _init = M.MPM.__init__


def init2(self, *a, **k):
    _init(self, *a, **k); self.dip = DIP; self.x_init = self.x.numpy().astype(float).copy(); SIMS.append(self)


M.MPM.__init__ = init2
fn = T.run_take(name, 1, h, n_run=NRUN); sim = SIMS[-1]; Z = np.load(fn); tips = Z["tips"]; f0 = int(Z["f0"]); runs = Z["runs"]; pn = list(Z["pnum"]); j = pn.index(1); i0, i1 = map(int, runs[j])
kd = i0 - f0 + int(np.argmin(tips[i0 - f0:i1 - f0 + 1, 2])); xy = tips[kd, :2]; P = sim.parts; l0 = h / 2
x0 = sim.x_init; x = sim.x.numpy().astype(float); F = sim.F.numpy().astype(float); sd = P["sd"]; xs = x + np.einsum("nij,nj->ni", F, sd); xs0 = x0 + sd
r0 = np.hypot(x0[:, 0] - xy[0], x0[:, 1] - xy[1]); ztop = float(xs0[:, 2].max()); dep0 = ztop - x0[:, 2]; J = np.linalg.det(F); sv = np.linalg.svd(F, compute_uv=False)
top = P["surf"] & (sd[:, 2] > 0.7 * np.linalg.norm(sd, axis=1)) & (sd[:, 2] > 0)
dz = xs[:, 2] - xs0[:, 2]; rings = [(0, 5), (5, 8), (8, 10), (10, 12), (12, 15), (15, 20), (20, 30), (30, 40), (40, 60)]
far = top & (r0 >= 40e-3) & (r0 < 60e-3); ref = float(np.median(dz[far]))
surf = [dict(r0_mm=a, r1_mm=b, n=int((top & (r0 >= 1e-3 * a) & (r0 < 1e-3 * b)).sum()), dz_mm=1e3 * float(np.median(dz[top & (r0 >= 1e-3 * a) & (r0 < 1e-3 * b)]) - ref),
             dz_min_mm=1e3 * float(dz[top & (r0 >= 1e-3 * a) & (r0 < 1e-3 * b)].min() - ref)) for a, b in rings]
cols = []
for (ra, rb) in ((0, 10), (10, 20)):
    for d0 in np.arange(0.0, 0.060, 0.006):
        m = (r0 >= 1e-3 * ra) & (r0 < 1e-3 * rb) & (dep0 >= d0) & (dep0 < d0 + 0.006)
        if m.sum():
            cols.append(dict(r0_mm=ra, r1_mm=rb, depth_mm=1e3 * d0, n=int(m.sum()), J_mean=float(J[m].mean()), J_min=float(J[m].min()), J_max=float(J[m].max()), J_sd=float(J[m].std()),
                             frac_J_lt_03=float((J[m] < 0.3).mean()), frac_J_gt_11=float((J[m] > 1.1).mean()), s_min_mean=float(sv[m, 2].mean()), s_min_min=float(sv[m, 2].min()),
                             s_max_mean=float(sv[m, 0].mean()), s_max_max=float(sv[m, 0].max()), Fzz_mean=float(F[m, 2, 2].mean()), Fzz_min=float(F[m, 2, 2].min()), Fzz_max=float(F[m, 2, 2].max())))
st = sim.state()[0]; V0 = P["V0"]
res = dict(name=name, h=h, dip=DIP, nrun=NRUN, frame_deep=kd + f0, frame_end=NRUN - 1 + f0, poke_xy=xy, tip_z_deep=float(tips[kd, 2]), tip_z_end=float(tips[NRUN - 1, 2]), ztop=ztop, surface=surf, columns=cols,
           e_el=st["e_el"], jmin_end=float(J.min()), vol_J_lt_03_ml=1e6 * float(V0[J < 0.3].sum()), vol_J_gt_12_ml=1e6 * float(V0[J > 1.2].sum()), vol_now_over_ref=float((V0 * J).sum() / V0.sum()),
           F_stick=Z["F"][0, :, 2])
T.jdump(res, f"{T.OUT}/diag_{name}.json")
print("diag %s h %.1f dip %.0f | residual dent under the stick (median, mm) %s | e_el %.4f J | J min %.3f | volume with J < 0.3: %.2f mL, J > 1.2: %.2f mL | total volume ratio %.5f" % (
    name, 1e3 * h, DIP, [(s["r0_mm"], s["r1_mm"], round(s["dz_mm"], 2)) for s in surf[:6]], st["e_el"], J.min(), res["vol_J_lt_03_ml"], res["vol_J_gt_12_ml"], res["vol_now_over_ref"]))
print("   under the stick (r < 10 mm) by depth: ", [(c["depth_mm"], round(c["J_mean"], 2), round(c["J_min"], 3), round(c["J_max"], 2)) for c in cols if c["r1_mm"] == 10])
