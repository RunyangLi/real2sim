"""patch8: start every poke replay with the body where the dataset shows it just before that poke (it slides on the table between pokes).
physid: sim setting 'al' (1 = place the mesh at the observed rest position before each poke; 0 = frame-0 position for all pokes, as before)."""
import hashlib

def sub(s, a, b, n=1):
    assert s.count(a) == n, (s.count(a), a[:70])
    return s.replace(a, b)

p = open("physid.py").read()
p = sub(p, "DEFAULT_SIM = dict(nu=0.1, mu=0.5, delta=0.0, skin=1.0, rho=1.0, fl=-1.0)", "DEFAULT_SIM = dict(nu=0.1, mu=0.5, delta=0.0, skin=1.0, rho=1.0, fl=-1.0, al=0.0)")
p = sub(p, " + (\"_f%g\" % sp[\"fl\"] if sp.get(\"fl\", -1.0) >= 0 else \"\")", " + (\"_f%g\" % sp[\"fl\"] if sp.get(\"fl\", -1.0) >= 0 else \"\") + (\"_al\" if sp.get(\"al\", 0.0) > 0 else \"\")")
p = sub(p, "        self.trk = dict(np.load(tracks)) if tracks and os.path.exists(tracks) else None\n",
        "        self.trk = dict(np.load(tracks)) if tracks and os.path.exists(tracks) else None\n"
        "        self.off = self.rest_offsets()\n")
p = sub(p, "    # ---------------------------------------------------------------- simulation cache\n",
        "    def rest_offsets(self, zmax=0.075, rad=0.038):\n"
        "        \"\"\"Horizontal shift of the body before each poke relative to frame 0: rounded-box pose fitted to the lower part of the dataset surface.\"\"\"\n"
        "        import drop_data as DD\n"
        "        H = 0.99 * 0.5 * np.asarray(self.info[\"ext\"], float); R0, t0, _, _ = DD.init_pose(self.pts[0], H, rad, n=4000)\n"
        "        low = lambda j: DD.fit_pose(self.pts[j][self.pts[j][:, 2] < zmax], H, rad, R0, t0)\n"
        "        ref = low(0)[1]; off = np.zeros((len(self.runs), 3)); self.yaw = np.zeros(len(self.runs))\n"
        "        for i, (a, b) in enumerate(self.runs):\n"
        "            fr = [j for j in range(a - 3, a) if j >= 0] or [0]; fits = [low(j) for j in fr]\n"
        "            off[i, :2] = np.median([f[1] for f in fits], axis=0)[:2] - ref[:2]\n"
        "            Rr = fits[-1][0] @ R0.T; self.yaw[i] = np.degrees(np.arctan2(Rr[1, 0], Rr[0, 0]))\n"
        "        return off\n\n"
        "    # ---------------------------------------------------------------- simulation cache\n")
p = sub(p, "                    jobs[self.path(sp, p)] = (self.V, self.T,", "                    jobs[self.path(sp, p)] = (self.V + (self.off[p - 1] if sp.get(\"al\", 0.0) > 0 else 0.0), self.T,")
open("physid.py", "w").write(p)
print("physid.py", hashlib.md5(open("physid.py", "rb").read()).hexdigest())
