"""patch11: broad relaxation spectrum. relax = 3 -> three terms at fixed times 3 ms, 30 ms, 0.3 s with fitted weights (0..0.8 step 0.1,
sum <= 0.9); agent menu item 'relax_spectrum'."""
import hashlib

def sub(s, a, b, n=1):
    assert s.count(a) == n, (s.count(a), a[:70])
    return s.replace(a, b)

p = open("physid.py").read()
p = sub(p, "G2 = np.round(np.arange(0.05, 0.51, 0.05), 2); T2 = np.array([3.0, 10.0, 30.0, 100.0])\n",
        "G2 = np.round(np.arange(0.05, 0.51, 0.05), 2); T2 = np.array([3.0, 10.0, 30.0, 100.0])\n"
        "G3 = np.round(np.arange(0.0, 0.81, 0.1), 2); TS = (float(T1[0]), float(T1[4]), float(T1[8]))   # spectrum: 3 ms, 30 ms, 0.3 s\n")
p = sub(p, "        elif nrelax == 1:\n            cands = [((g, t),) for g in G1 for t in T1]\n        else:\n",
        "        elif nrelax == 1:\n            cands = [((g, t),) for g in G1 for t in T1]\n"
        "        elif nrelax == 3:                                                 # broad spectrum: fixed times, fitted weights\n"
        "            cands = [((g1, TS[0]), (g2, TS[1]), (g3, TS[2])) for g1 in G3 for g2 in G3 for g3 in G3 if g1 + g2 + g3 <= 0.9 + 1e-9]\n"
        "        else:\n")
p = sub(p, "            rng[\"g2\"] = [min(a[2][1][0] for a in near), max(a[2][1][0] for a in near)]; rng[\"tau2\"] = [min(a[2][1][1] for a in near), max(a[2][1][1] for a in near)]\n",
        "            rng[\"g2\"] = [min(a[2][1][0] for a in near), max(a[2][1][0] for a in near)]; rng[\"tau2\"] = [min(a[2][1][1] for a in near), max(a[2][1][1] for a in near)]\n"
        "        if nrelax >= 3:\n"
        "            rng[\"g3\"] = [min(a[2][2][0] for a in near), max(a[2][2][0] for a in near)]\n")
open("physid.py", "w").write(p)

a = open("agent_loop.py").read()
a = sub(a, "    \"stop\": \"Stop: no remaining edit is expected to lower the validation objective.\",\n",
        "    \"relax_spectrum\": \"Replace the relaxation terms by a broad spectrum: three terms at fixed times 3 ms, 30 ms and 0.3 s with fitted weights, so the \"\n"
        "                      \"energy loss depends little on how fast and how long the body is loaded (drops are short stiff impacts, pokes are slow). \"\n"
        "                      \"No poke simulation needed.\",\n"
        "    \"stop\": \"Stop: no remaining edit is expected to lower the validation objective.\",\n")
a = sub(a, "    if choice in (\"relax1\", \"relax2\"):\n        new = dict(sim=dict(spec[\"sim\"]), relax=1 if choice == \"relax1\" else 2)\n",
        "    if choice in (\"relax1\", \"relax2\", \"relax_spectrum\"):\n        new = dict(sim=dict(spec[\"sim\"]), relax={\"relax1\": 1, \"relax2\": 2, \"relax_spectrum\": 3}[choice])\n")
a = sub(a, "not (choice == \"relax2\" and spec[\"relax\"] < 1) and not (choice in (\"relax1\", \"relax2\") and status[choice] == \"accepted\")",
        "not (choice == \"relax2\" and spec[\"relax\"] != 1) and not (choice in (\"relax1\", \"relax2\", \"relax_spectrum\") and status[choice] == \"accepted\")")
open("agent_loop.py", "w").write(a)
for f in ("physid.py", "agent_loop.py"):
    print(f, hashlib.md5(open(f, "rb").read()).hexdigest())
