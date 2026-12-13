"""patch10: dropping takes enter the identification.
physid   exact relaxation kernel for a force that is linear between frames (same meaning of E and the terms as in the drop replay);
         tau1 grid from 3 ms; relaxation candidates whose poke force rms is within 15 % of the best are re-ranked with the fitted drop;
         every set's J gets (centre-height rms / 10 mm)^2 per dropping take.
agent    start structure = body on the table (friction --fl) placed per poke (--al); drops attached with --drops ...; prompts mention the drops."""
import hashlib

def sub(s, a, b, n=1):
    assert s.count(a) == n, (s.count(a), a[:70])
    return s.replace(a, b)

p = open("physid.py").read()
p = sub(p, "SIG_F, SIG_S, SIG_T = 3.0, 0.002, 0.003\n", "SIG_F, SIG_S, SIG_T = 3.0, 0.002, 0.003\nSIG_H = 0.010\n")
p = sub(p, "T1 = np.round(np.geomspace(0.03, 3.0, 13), 3)", "T1 = np.round(np.geomspace(0.003, 3.0, 13), 4)")
p = sub(p, "        self._shape = {}\n", "        self._shape = {}; self.drop = None; self.drop_sets = {}; self._dcache = {}; self.drop_workers = 8\n")
p = sub(p, "        A = {float(t): np.tril(np.exp(-lag / t)) @ dF for t in np.r_[T1, T2]}\n",
        "        A = {float(t): (t / dt) * (1.0 - np.exp(-dt / t)) * (np.tril(np.exp(-lag / t)) @ dF) for t in np.r_[T1, T2]}   # Fe linear between frames\n")
p = sub(p, "        best = min(allr, key=lambda a: a[0]); near = [a for a in allr if a[0] <= 1.05 * best[0]]\n",
        "        best = min(allr, key=lambda a: a[0]); near = [a for a in allr if a[0] <= 1.05 * best[0]]\n"
        "        if self.drop is not None and self.drop_sets.get(\"train\"):\n"
        "            best, near = self.joint_pick(sp, allr)\n")
p = sub(p, "    # ---------------------------------------------------------------- shape and tracking\n",
        "    # ---------------------------------------------------------------- dropping takes\n"
        "    def attach_drops(self, dp, sets, workers=8):\n"
        "        self.drop = dp; self.drop_sets = dict(sets); self.drop_workers = workers\n"
        "        dp.run_metrics([(0, dict(E=E0, nu=0.1, terms=(), mu_f=0.5))], 1)       # compiles the CPU kernels once, in this process\n\n"
        "    def drop_metrics(self, sp, cands, drops):\n"
        "        \"\"\"Drop replays for (E, terms) candidates with this simulation setting's Poisson ratio and table friction; cached.\"\"\"\n"
        "        mu_f = sp[\"fl\"] if sp.get(\"fl\", -1.0) >= 0 else 0.5; todo = {}; keys = []\n"
        "        for E, terms in cands:\n"
        "            th = dict(E=float(E), nu=float(sp[\"nu\"]), terms=tuple((float(g), float(t)) for g, t in terms), mu_f=float(mu_f))\n"
        "            for i in drops:\n"
        "                k = (round(th[\"E\"]), th[\"nu\"], th[\"terms\"], th[\"mu_f\"], i); keys.append(k)\n"
        "                if k not in self._dcache:\n"
        "                    todo[k] = (i, th)\n"
        "        if todo:\n"
        "            t0 = time.time(); res = self.drop.run_metrics(list(todo.values()), self.drop_workers)\n"
        "            for k, m in zip(todo, res):\n"
        "                self._dcache[k] = {q: m[q] for q in (\"ok\", \"rH\", \"rD\", \"apex\")}\n"
        "            print(f\"   simulated {len(todo)} drops in {time.time()-t0:.0f} s\", flush=True)\n"
        "        it = iter(keys)\n"
        "        return [[self._dcache[next(it)] for _ in drops] for _ in cands]\n\n"
        "    def joint_pick(self, sp, allr, tol=1.15, nmax=128):\n"
        "        \"\"\"Among relaxation candidates whose poke force rms is within `tol` of the best, the one with the lowest\n"
        "        (force rms / SIG_F)^2 + sum over fitted drops (centre-height rms / SIG_H)^2; near-optimal = within 10 % of that.\"\"\"\n"
        "        allr = sorted(allr, key=lambda a: a[0]); c = [a for a in allr if a[0] <= tol * allr[0][0]]\n"
        "        if len(c) > nmax:\n"
        "            c = c[:48] + [c[i] for i in np.unique(np.linspace(48, len(c) - 1, nmax - 48).astype(int))]\n"
        "        M = self.drop_metrics(sp, [(a[1] * E0, a[2]) for a in c], self.drop_sets[\"train\"])\n"
        "        J = [(a[0] / SIG_F) ** 2 + sum((m[\"rH\"] / SIG_H) ** 2 for m in ms) for a, ms in zip(c, M)]\n"
        "        k = int(np.argmin(J))\n"
        "        return c[k], [a for a, j in zip(c, J) if j <= 1.1 * J[k]]\n\n"
        "    # ---------------------------------------------------------------- shape and tracking\n")
p = sub(p, "        return out\n\n    # ---------------------------------------------------------------- silhouette IoU (evaluation only)\n",
        "        if self.drop is not None:\n"
        "            for n in sets:\n"
        "                if self.drop_sets.get(n):\n"
        "                    ms = self.drop_metrics(sp, [(out[\"E\"], [tuple(t) for t in out[\"terms\"]])], self.drop_sets[n])[0]; s = out[\"sets\"][n]\n"
        "                    s[\"J_poke\"] = s[\"J\"]; s[\"J\"] = float(s[\"J\"] + sum((m[\"rH\"] / SIG_H) ** 2 for m in ms))\n"
        "                    s[\"drop\"] = dict(ids=[i + 1 for i in self.drop_sets[n]], ok=[bool(m[\"ok\"]) for m in ms], rH=[1e3 * m[\"rH\"] for m in ms],\n"
        "                                     rD=[1e3 * m[\"rD\"] for m in ms], apex=[1e3 * m[\"apex\"] for m in ms])\n"
        "        return out\n\n    # ---------------------------------------------------------------- silhouette IoU (evaluation only)\n")
open("physid.py", "w").write(p)

a = open("agent_loop.py").read()
a = sub(a, "time tau1 from 0.03 to 3 s", "time tau1 from 0.003 to 3 s")
a = sub(a, "          \"(tracking error rms / 3 mm)^2; you cannot change it. Continuous parameters are fitted numerically (Young's modulus E in closed form). \"\n",
        "          \"(tracking error rms / 3 mm)^2 for the pokes, plus (centre-height error rms / 10 mm)^2 for every dropping take in the set; you cannot change it. \"\n"
        "          \"The dice rests on a table (friction 0.3, not glued) and is placed where the meshes show it before each poke. The same dice was also dropped \"\n"
        "          \"onto the floor (three takes, impact speed about 5 m/s, 60 fps surface meshes, no force): a dynamic simulation with the SAME modulus, Poisson \"\n"
        "          \"ratio and relaxation terms replays each drop and its bounce is compared with the data. The drops respond to stiffness and relaxation at \"\n"
        "          \"5-20 ms, the pokes at 0.03-1 s. Continuous parameters are fitted numerically (Young's modulus E in closed form from the poke force; the \"\n"
        "          \"relaxation terms are chosen jointly on the poke force and the fitted drop). \"\n")
a = sub(a, "def fmt_set(s):\n", "def fmt_drop(s):\n    d = s.get(\"drop\")\n    if not d:\n        return \"\"\n"
        "    r = lambda v: [round(float(x), 1) for x in v]\n"
        "    return (f\" | drop {d['ids']}: centre-height error rms {r(d['rH'])} mm, apex error {r(d['apex'])} mm (simulated minus measured), \"\n"
        "            f\"surface distance rms {r(d['rD'])} mm; J of the pokes alone {s['J_poke']:.2f}\")\n\n\ndef fmt_set(s):\n")
a = sub(a, "            f\"(rms {s['rT']:.2f}; observed motion of the tracked points {s['obs_motion']:.2f} mm)\")\n",
        "            f\"(rms {s['rT']:.2f}; observed motion of the tracked points {s['obs_motion']:.2f} mm)\" + fmt_drop(s))\n")
a = sub(a, "f\"simulation parameters: nu {sp['nu']}, friction {sp['mu']}, ", "f\"simulation parameters: nu {sp['nu']}, stick friction {sp['mu']}, table friction {sp.get('fl', -1):g}, ")
a = sub(a, "    ap.add_argument(\"--rounds\", type=int, default=8);", "    ap.add_argument(\"--drops\", default=None); ap.add_argument(\"--drop_mesh\", default=None); ap.add_argument(\"--drop_poses\", default=None)\n"
        "    ap.add_argument(\"--drop_flight\", default=None); ap.add_argument(\"--drop_workers\", type=int, default=56)\n"
        "    ap.add_argument(\"--fl\", type=float, default=0.3); ap.add_argument(\"--al\", type=float, default=2.0)\n"
        "    ap.add_argument(\"--rounds\", type=int, default=8);")
a = sub(a, "    log(f\"=== agent loop, policy {a.policy},", "    START = dict(PI.DEFAULT_SIM, fl=a.fl, al=a.al)\n"
        "    if a.drops:\n"
        "        import drop_eval as DE\n"
        "        pr.attach_drops(DE.DropProblem(a.drops, a.drop_mesh, a.drop_poses, a.drop_flight), {\"train\": (0,), \"val\": (1,), \"test\": (2,)}, a.drop_workers)\n"
        "    log(f\"=== agent loop, policy {a.policy},")
a = sub(a, "dict(PI.DEFAULT_SIM)", "dict(START)", 3)
a = sub(a, "\"\\ntrain (pokes 1-2): \"", "\"\\ntrain (pokes 1-2, drop 1): \"")
a = sub(a, "\"\\nvalidation (poke 3): \"", "\"\\nvalidation (poke 3, drop 2): \"")
open("agent_loop.py", "w").write(a)
for f in ("physid.py", "agent_loop.py"):
    print(f, hashlib.md5(open(f, "rb").read()).hexdigest())
