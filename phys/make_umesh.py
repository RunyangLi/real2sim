"""Unified rounded dice meshes (same geometry as the drop mesh: half sizes H, edge radius RAD) at several element sizes."""
import sys, numpy as np, drop_sim as DS
M = np.load("takes/dice_mesh_d22.npz"); H, RAD = M["H"], float(M["RAD"])
for s in [float(x) for x in sys.argv[1:]]:
    V, T, tri, info = DS.make_mesh(H, RAD, s); alt, vol = DS.altitude(V, T)
    np.savez_compressed("takes/dice_mesh_u%d.npz" % round(1e3 * s), V=V, T=T, tri=tri, H=H, RAD=RAD)
    print("u%d: %d nodes, %d tets, %d tris, volume %.3f l, min altitude %.1f mm" % (round(1e3 * s), len(V), len(T), len(tri), 1e3 * vol.sum(), 1e3 * alt.min()))
