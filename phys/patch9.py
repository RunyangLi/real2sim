"""patch9: the body also turns about the vertical axis between pokes. 'al' = 2 places the mesh at the observed position AND yaw before each poke
(al = 1 keeps the translation-only placement of patch8)."""
import hashlib

def sub(s, a, b, n=1):
    assert s.count(a) == n, (s.count(a), a[:70])
    return s.replace(a, b)

p = open("physid.py").read()
p = sub(p, " + (\"_al\" if sp.get(\"al\", 0.0) > 0 else \"\")", " + ({0: \"\", 1: \"_al\", 2: \"_al2\"}[int(sp.get(\"al\", 0.0))])")
p = sub(p, "        ref = low(0)[1]; off = np.zeros((len(self.runs), 3)); self.yaw = np.zeros(len(self.runs))\n",
        "        ref = low(0)[1]; off = np.zeros((len(self.runs), 3)); self.yaw = np.zeros(len(self.runs)); self.ref = np.r_[ref[:2], 0.0]\n")
p = sub(p, "        return off\n\n    # ---------------------------------------------------------------- simulation cache\n",
        "        return off\n\n"
        "    def placed(self, p, al):\n"
        "        \"\"\"Mesh nodes for poke p: al 0 = frame-0 pose, 1 = shifted, 2 = shifted and turned about the vertical axis through the body centre.\"\"\"\n"
        "        if al <= 0:\n"
        "            return self.V\n"
        "        V = self.V\n"
        "        if al >= 2:\n"
        "            c, s = np.cos(np.radians(self.yaw[p - 1])), np.sin(np.radians(self.yaw[p - 1]))\n"
        "            V = (V - self.ref) @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) + self.ref\n"
        "        return V + self.off[p - 1]\n\n"
        "    # ---------------------------------------------------------------- simulation cache\n")
p = sub(p, "(self.V + (self.off[p - 1] if sp.get(\"al\", 0.0) > 0 else 0.0), self.T,", "(self.placed(p, int(sp.get(\"al\", 0.0))), self.T,")
open("physid.py", "w").write(p)
print("physid.py", hashlib.md5(open("physid.py", "rb").read()).hexdigest())
