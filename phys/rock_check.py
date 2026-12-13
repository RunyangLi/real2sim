"""Does the dice tilt or slide on the table during the pokes?  Rigid pose of a rounded box fitted to the LOWER part of the dataset
surface (below the dent) in every frame of the poke take; tilt = angle of the body's up axis from the vertical."""
import sys, numpy as np
import drop_data as DD
from poke_real import load_take, box_mesh_from_hull
from poke_obj import split_by_force

if __name__ == "__main__":
    tk = load_take("takes/FoamDice_T1.npz"); pts = np.load("takes/FoamDice_T1_frames.npz")["pts"].astype(float)
    V, T, info = box_mesh_from_hull(tk["hull"], 0.02); H = 0.99 * 0.5 * np.asarray(info["ext"], float); RAD = 0.038
    runs = split_by_force(tk["F"][:, 2]); zmax = float(sys.argv[1]) if len(sys.argv) > 1 else 0.075
    n = len(pts); R = np.zeros((n, 3, 3)); t = np.zeros((n, 3)); e = np.zeros(n)
    sel = lambda j: pts[j][pts[j][:, 2] < zmax]
    R[0], t[0], e[0], _ = DD.init_pose(pts[0], H, RAD, n=4000)                 # whole body at rest
    for j in range(n):
        R[j], t[j], e[j], _ = DD.fit_pose(sel(j), H, RAD, R[max(j - 1, 0)], t[max(j - 1, 0)])
    k = int(np.argmax(np.abs(R[0][2])))                                        # body axis that points up
    up = R[:, :, k] * np.sign(R[0][2, k]); tilt = np.degrees(np.arccos(np.clip(up[:, 2], -1, 1)))
    rest = [j for j in range(n) if all(not (a - 2 <= j <= b + 2) for a, b in runs)]
    t0 = np.median(t[rest], axis=0); up0 = np.median(up[rest], axis=0)
    print("box half sizes %s mm, edge radius %.0f mm; points used per frame %d..%d; fit residual rms median %.2f mm" % (
        np.round(1e3 * H, 1), 1e3 * RAD, min(len(sel(j)) for j in range(n)), max(len(sel(j)) for j in range(n)), 1e3 * np.median(e)))
    print("rest frames: centre %s mm, tilt %.2f deg (std %.2f), centre std %s mm" % (np.round(1e3 * t0, 1), np.median(tilt[rest]), np.std(tilt[rest]), np.round(1e3 * t[rest].std(0), 2)))
    for p, (a, b) in enumerate(runs):
        kd = a + int(np.argmin(tk["tip"][a : b + 1, 2])); d = 1e3 * (t[kd] - t0); du = up[kd] - up0
        tip = tk["tip"][kd]
        print("poke %d deepest frame %d: stick tip at (%.0f, %.0f) mm from the dice centre, height %.0f mm; centre moved (%.1f, %.1f, %.1f) mm; tilt %.2f deg toward (%.2f, %.2f); "
              "top would move (%.1f, %.1f) mm from this tilt alone" % (p + 1, kd + 1, 1e3 * (tip[0] - t0[0]), 1e3 * (tip[1] - t0[1]), 1e3 * tip[2], d[0], d[1], d[2], tilt[kd],
              du[0] / max(np.hypot(du[0], du[1]), 1e-9), du[1] / max(np.hypot(du[0], du[1]), 1e-9), 160 * du[0], 160 * du[1]))
        print("    tilt [deg] every 3 frames:", np.round(tilt[a : b + 1 : 3], 2).tolist())
        print("    centre shift x, y [mm] every 3 frames:", np.round(1e3 * (t[a : b + 1 : 3, :2] - t0[:2]), 1).tolist())
    np.savez("out/rock_check.npz", R=R, t=t, e=e, tilt=tilt, up=up, runs=np.array(runs), H=H, RAD=RAD)
