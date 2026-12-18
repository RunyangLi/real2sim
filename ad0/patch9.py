"""patch 9: point clouds of the contact frames out of the objective by default (cont=1 puts them back). Objective = force + point clouds of the
frames without contact (settled shape) + regulariser. The contact-frame term (78 frames x 3000 points) was ~10x the force term and jumped with
the die's small rigid motion on the floor (0.06 mm of geometry moved it by ~2e5), which stalled the material fit."""
def sub(fn, old, new, n=1):
    s = open(fn).read(); assert s.count(old) == n, (fn, old[:60], s.count(old)); open(fn, "w").write(s.replace(old, new))

sub("ad_real.py", """    obs = Pb.synth(mesh, cfg, pokes, np.zeros(par.ns), th_t, npts=3000, n_free=10)                    # truth geometry = g5 (a = 0)
""", """    obs = Pb.synth(mesh, cfg, pokes, np.zeros(par.ns), th_t, npts=3000, n_free=10)                    # truth geometry = g5 (a = 0)
    if opt.get("cont", "0") != "1":
        obs["pc_cont"] = {p: {} for p in obs["pc_cont"]}; say("objective: force + point clouds of the frames without contact (contact-frame clouds left out; cont=1 includes them)")
""")
print("patch9 applied")
