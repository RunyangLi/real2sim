"""Poses, flight model and floor heights of the dropping takes.   python drop_prep.py DATA MESH OUT_POSES OUT_FLIGHT"""
import os, sys, numpy as np
import drop_data as DD

if __name__ == "__main__":
    data, mesh, out_p, out_f = sys.argv[1:5]
    if not os.path.exists(mesh):                                            # build the rounded-box mesh (size from the poke take, see drop_sim.make_mesh)
        import drop_sim as DS
        H = 0.99 * 0.5 * np.array([float(v) for v in sys.argv[5].split(",")]); RAD = 0.038; V, T, tri, info = DS.make_mesh(H, RAD, float(sys.argv[6]))
        np.savez_compressed(mesh, V=V, T=T, tri=tri, H=H, RAD=RAD); print("mesh: nodes %d, tets %d, surface triangles %d," % (len(V), len(T), len(tri)), info)
    M = np.load(mesh); H, RAD = M["H"], float(M["RAD"]); drops = DD.load_drops(data); poses = []; allseg = []; meta = []; zf = []
    for i, d in enumerate(drops):
        R, t, e = DD.track_poses(d["pts"], H, RAD); low = DD.low_point(R, t, H, RAD); poses.append(dict(R=R, t=t, e=e, low=low, w=DD.spin(R)))
        ok = low > 0.03; j = 0
        while j < len(ok):
            if ok[j]:
                k = j
                while k + 1 < len(ok) and ok[k + 1]:
                    k += 1
                if k - j + 1 >= 5:
                    allseg.append(t[j : k + 1]); meta.append((i, j, k))
                j = k + 1
            else:
                j += 1
        zf.append(float(d["zlow"][low < 0.02].min()))                       # floor: lowest dataset points while in contact
    ff = DD.fit_flights(allseg)
    np.savez(out_p, **{f"{k}{i}": p[k] for i, p in enumerate(poses) for k in p}, H=H, RAD=RAD)
    np.savez(out_f, g_eff=ff["g_eff"], k=ff["k"], states=ff["states"], meta=np.array(meta), zf=np.array(zf))
    print("pose residual rms median [mm]:", [round(1e3 * float(np.median(p["e"])), 2) for p in poses])
    print("flight segments (drop, first, last frame, 0-based):", meta)
    print("g_eff %.3f m/s2, drag k %.4f 1/m, flight residual rms %.2f mm; floor heights [mm] %s" % (ff["g_eff"], ff["k"], 1e3 * ff["rms"], np.round(1e3 * np.array(zf), 1).tolist()))
