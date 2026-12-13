"""patch12: leave-one-drop-out validation.
physid  Problem.evaluate_cv: the material (E and relaxation) is fitted on pokes 1-2 and all drops but one; the left-out drop and poke 3
        score it; J_val = mean over the three folds. J_train, the reported material and the test poke use the fit on all drops.
agent   --drop_cv switches every evaluation to evaluate_cv and says so in the prompts."""
import hashlib

def sub(s, a, b, n=1):
    assert s.count(a) == n, (s.count(a), a[:70])
    return s.replace(a, b)

p = open("physid.py").read()
p = sub(p, "    # ---------------------------------------------------------------- silhouette IoU (evaluation only)\n",
        "    def evaluate_cv(self, spec, fit=(1, 2), val=(3,), test=(4,)):\n"
        "        \"\"\"Leave-one-drop-out: J_val = mean over folds of [val pokes + left-out drop], each fold's material fitted on the fit pokes and the\n"
        "        other drops. J_train, the reported material and the test pokes use the material fitted on the fit pokes and all drops.\"\"\"\n"
        "        drops = tuple(sorted(set(i for v in self.drop_sets.values() for i in v))); keep = dict(self.drop_sets); folds = []\n"
        "        try:\n"
        "            self.drop_sets = {\"train\": drops}\n"
        "            out = Problem.evaluate(self, spec, fit=fit, sets={\"train\": fit, \"test\": test})\n"
        "            for k in drops:\n"
        "                self.drop_sets = {\"train\": tuple(i for i in drops if i != k), \"val\": (k,)}\n"
        "                ek = Problem.evaluate(self, spec, fit=fit, sets={\"val\": val})\n"
        "                folds.append(dict(ek[\"sets\"][\"val\"], E=ek[\"E\"], E_inf=ek[\"E_inf\"], terms=ek[\"terms\"]))\n"
        "        finally:\n"
        "            self.drop_sets = keep\n"
        "        v = dict(folds[0]); m = lambda q: float(np.mean([f[q] for f in folds]))\n"
        "        for q in (\"J\", \"J_poke\", \"rF\"):\n"
        "            v[q] = m(q)\n"
        "        v[\"bias\"] = {b: float(np.mean([f[\"bias\"][b] for f in folds])) for b in folds[0][\"bias\"]}\n"
        "        v[\"peak_err_pct\"] = [round(float(x), 1) for x in np.mean([f[\"peak_err_pct\"] for f in folds], axis=0)]\n"
        "        v[\"drop\"] = dict(ids=[f[\"drop\"][\"ids\"][0] for f in folds], ok=[f[\"drop\"][\"ok\"][0] for f in folds], rH=[f[\"drop\"][\"rH\"][0] for f in folds],\n"
        "                         rD=[f[\"drop\"][\"rD\"][0] for f in folds], apex=[f[\"drop\"][\"apex\"][0] for f in folds])\n"
        "        v[\"folds\"] = [dict(drop=f[\"drop\"][\"ids\"][0], J=f[\"J\"], E=f[\"E\"], E_inf=f[\"E_inf\"], terms=f[\"terms\"]) for f in folds]\n"
        "        out[\"sets\"] = {\"train\": out[\"sets\"][\"train\"], \"val\": v, \"test\": out[\"sets\"][\"test\"]}\n"
        "        return out\n\n"
        "    # ---------------------------------------------------------------- silhouette IoU (evaluation only)\n")
open("physid.py", "w").write(p)

a = open("agent_loop.py").read()
a = sub(a, "    ap.add_argument(\"--fl\", type=float, default=0.3);", "    ap.add_argument(\"--drop_cv\", action=\"store_true\"); ap.add_argument(\"--fl\", type=float, default=0.3);")
a = sub(a, "        pr.attach_drops(DE.DropProblem(a.drops, a.drop_mesh, a.drop_poses, a.drop_flight), {\"train\": (0,), \"val\": (1,), \"test\": (2,)}, a.drop_workers)\n",
        "        pr.attach_drops(DE.DropProblem(a.drops, a.drop_mesh, a.drop_poses, a.drop_flight), {\"train\": (0,), \"val\": (1,), \"test\": (2,)}, a.drop_workers)\n"
        "    if a.drops and a.drop_cv:\n"
        "        pr.evaluate = lambda spec, fit=(1, 2), sets=None: pr.evaluate_cv(spec, fit=fit)\n"
        "    TRL = \"pokes 1-2, all three drops\" if a.drop_cv else \"pokes 1-2, drop 1\"\n"
        "    VAL = \"poke 3; each drop predicted from the fit on the other two drops, mean over the three folds\" if a.drop_cv else \"poke 3, drop 2\"\n"
        "    SYS = SYSTEM + (\" Validation is leave-one-drop-out: each drop is predicted by the material fitted to pokes 1-2 and the other two drops; \"\n"
        "                    \"the validation J is the mean over the three folds (each with poke 3). The test set is poke 4.\" if a.drop_cv else \"\")\n")
a = sub(a, "\"\\ntrain (pokes 1-2, drop 1): \"", "\"\\ntrain (\" + TRL + \"): \"")
a = sub(a, "\"\\nvalidation (poke 3, drop 2): \"", "\"\\nvalidation (\" + VAL + \"): \"")
a = sub(a, "{\"role\": \"system\", \"content\": SYSTEM}", "{\"role\": \"system\", \"content\": SYS}")
open("agent_loop.py", "w").write(a)
for f in ("physid.py", "agent_loop.py"):
    print(f, hashlib.md5(open(f, "rb").read()).hexdigest())
