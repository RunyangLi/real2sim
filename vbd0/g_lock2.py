"""Revised patch criterion of the lock (docs/vbd0_rules.md section 6, deviation 3): systematic residual s = sqrt(max(area-weighted mean square of the patch means
- area-weighted mean square of their standard errors, 0)) <= 0.1 mm. Computed from the patch table stored in out/{tag}/result.json (no refit).  python g_lock2.py TAG..."""
import os, sys, json, numpy as np
A0 = os.path.expanduser("~/r2s_pokeflex/vbd0")
for tag in sys.argv[1:]:
    fn = f"{A0}/out/{tag}/result.json"; r = json.load(open(fn)); pt = r["final"]["patch_table"]; a = np.array([p["area_cm2"] for p in pt]); m = np.array([p["mean_mm"] for p in pt]); se = np.array([p["thr_mm"] for p in pt]) / 2.0
    ms = float((a * m ** 2).sum() / a.sum()); mse = float((a * se ** 2).sum() / a.sum()); s = float(np.sqrt(max(ms - mse, 0.0))); sd = float(np.sqrt((2 * (a * se ** 2) ** 2).sum()) / a.sum())
    lock = dict(r["lock"], patch=bool(s <= 0.1)); out = dict(tag=tag, s_mm=s, ms_patch_mm2=ms, ms_se_mm2=mse, noise_sd_mm2=sd, s_band_mm=[float(np.sqrt(max(ms - mse - sd, 0))), float(np.sqrt(ms - mse + sd))], tol_mm=0.1,
                                                       old_patch_ok_area=r["final"]["patch_ok_area"], lock=lock, lock_pass=bool(all(lock.values())))
    json.dump(out, open(f"{A0}/out/{tag}/lock2.json", "w"), indent=1); print(tag, f"s = {s:.4f} mm (band {out['s_band_mm'][0]:.3f}-{out['s_band_mm'][1]:.3f}), tolerance 0.1 -> patch {lock['patch']}; lock {lock} -> pass {out['lock_pass']}")
