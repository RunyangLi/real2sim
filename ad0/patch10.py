"""patch 10: rigid pose of the start shape estimated from the point clouds of the frames without contact before any fit (the pose is a nuisance
parameter, as in the G stage): ICP of the simulated settled surface onto the clouds, the body re-placed so that R0 X' + tp = Rw (R0 X + tp) + tw,
re-settled and repeated. Scenario A's start shape (vbd0 G result) is 2.48 mm off in the body frame but 0.27 mm after rigid alignment; without
this the point-cloud fit bent the surface to explain the offset (0.27 -> 0.81 mm after alignment). pose=0 switches it off."""
def sub(fn, old, new, n=1):
    s = open(fn).read(); assert s.count(old) == n, (fn, old[:60], s.count(old)); open(fn, "w").write(s.replace(old, new))

sub("ad_real.py", "def kabsch(X, Y, idx):", '''def align_pose(V, mesh, cfg, th, obs, say, outer=3, inner=12):
    """Rigid pose of the shape V from the point clouds of the frames without contact: ICP (closest points) of the simulated settled surface onto
    the clouds, body re-placed so that R0 X' + tp = Rw (R0 X + tp) + tw, re-settled; repeated `outer` times."""
    tri = mesh["tri"]; P = np.concatenate(obs["pc_free"]); R0 = np.asarray(cfg["R0"], float); tp = np.asarray(cfg["tp"], float); V = np.array(V, float)
    for it in range(outer):
        Y = S.Sim(dict(mesh, X0=V), cfg).forward(V, th, [])["xs_settle"]; Rw = np.eye(3); tw = np.zeros(3); cY = Y.mean(0)
        for k in range(inner):
            c = G.correspond(Y, tri, P); Q = (c["w"][:, :, None] * Y[tri[c["t"]]]).sum(1)
            if k == 0:
                d0 = float(np.sqrt(((Q - P) ** 2).sum(1).mean()))
            cq, cp = Q.mean(0), P.mean(0); U, _, Vt = np.linalg.svd((Q - cq).T @ (P - cp)); dd = np.sign(np.linalg.det(U @ Vt)); Ri = (U @ np.diag([1.0, 1.0, dd]) @ Vt).T
            ti = cp - Ri @ cq; Y = Y @ Ri.T + ti; Rw = Ri @ Rw; tw = Ri @ tw + ti
        c = G.correspond(Y, tri, P); Q = (c["w"][:, :, None] * Y[tri[c["t"]]]).sum(1); d1 = float(np.sqrt(((Q - P) ** 2).sum(1).mean()))
        ang = float(np.degrees(np.arccos(np.clip((np.trace(Rw) - 1) / 2, -1, 1))))
        say(f"   pose step {it + 1}: rotation {ang:.3f} deg, centroid shift {1e3 * np.linalg.norm(Rw @ cY + tw - cY):.3f} mm, cloud-to-surface rms {1e3 * d0:.3f} -> {1e3 * d1:.3f} mm")
        V = ((V @ R0.T + tp) @ Rw.T + tw - tp) @ R0
    return V


def kabsch(X, Y, idx):''')
sub("ad_real.py", """    th0 = np.array([th_t[0] + np.log(1.35), 0.25]); say(f"start geometry: {src}; start material mu +35 %, nu 0.25")
""", """    th0 = np.array([th_t[0] + np.log(1.35), 0.25]); say(f"start geometry: {src}; start material mu +35 %, nu 0.25")
    if opt.get("pose", "1") == "1":
        say("rigid pose of the start shape from the clouds of the frames without contact (ICP)"); Vstart = align_pose(Vstart, mesh, cfg, th0, obs, say)
        mesh_s = dict(mesh, X0=Vstart); par = G.Param(Vstart, mesh["T"], mesh["tri"])
""")
print("patch10 applied")
