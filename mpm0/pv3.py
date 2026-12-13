import hashlib
s = open('mpm_core.py').read()
assert hashlib.md5(s.encode()).hexdigest() == '8334e368c0ec3286184cefc231d76ce4', 'not v1'
open('mpm_core_v1.py', 'w').write(s)
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
rep("    mv = mv + dt * (nf + ncs)\n", "    fcon = nf + ncs\n    mv = mv + dt * fcon\n")
rep("    A = mi * C[p] - (dt * V0[p] * 4.0 / (h * h)) * (P * wp.transpose(Fp))\n", "    A = mi * C[p] - (dt * V0[p] * 4.0 / (h * h)) * (P * wp.transpose(Fp)) + (dip * dt * 4.0 / (h * h)) * wp.outer(fcon, xs - xp)\n")
rep("epen: wp.array(dtype=float), bad: wp.array(dtype=wp.int32)):\n    p = wp.tid()", "epen: wp.array(dtype=float), bad: wp.array(dtype=wp.int32),\n          dip: float):\n    p = wp.tid()")
rep("self.Pst, self.Pes, self.wel, self.wka, self.epen, self.bad], device=d)", "self.Pst, self.Pes, self.wel, self.wka, self.epen, self.bad, float(self.dip)], device=d)")
rep("self.fs_acc = np.zeros((ni, 5, 3)); self.lat1d = 0; self.kdrag = 0.0", "self.fs_acc = np.zeros((ni, 5, 3)); self.lat1d = 0; self.kdrag = 0.0; self.dip = 1.0")
rep("N = len(X); surf = S[\"d0\"] < 2.0 * l0\n    sA = np.where(surf, S[\"V\"] * (1.0 - S[\"d0\"] / (2.0 * l0)) / l0, S[\"V\"] ** (2.0 / 3.0)); sd", "N = len(X); bd = band * l0; surf = S[\"d0\"] < bd\n    sA = np.where(surf, 2.0 * S[\"V\"] * (1.0 - S[\"d0\"] / bd) / bd, S[\"V\"] ** (2.0 / 3.0)); sd")
rep("def make_parts(S, R0=np.eye(3), t0=np.zeros(3), n_inst=1):", "def make_parts(S, R0=np.eye(3), t0=np.zeros(3), n_inst=1, band=2.0):")
rep("        d = self.device; nx, ny, nz = self.dims; self.g.zero_()\n", "        d = self.device; nx, ny, nz = self.dims; self.g.zero_(); self.org_last = self.org_np\n")
rep("ijk = np.argwhere(nzr); xi = (ijk + self.org_np[k]) * self.h;", "ijk = np.argwhere(nzr); xi = (ijk + self.org_last[k]) * self.h;")
open('mpm_core.py', 'w').write(s); print('patched', hashlib.md5(s.encode()).hexdigest())
