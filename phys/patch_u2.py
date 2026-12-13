s = open("unified_sim.py").read()
R = [("                 gravity=9.81, settle=0.3, settle_damp=30.0, damp=0.0, keep=None, skin_frac=0.0):",
      "                 gravity=9.81, settle=0.3, settle_damp=30.0, damp=0.0, keep=None, skin_frac=0.0, anchors=None):"),
     ("            X[k] = x.numpy()[keep]; F[k] = np.array(fs.numpy()[0]) / sub; Ff[k] = en.numpy()[1] / sub\n        return dict(x=X, F=F, Ffloor=Ff, dt=dt, sub=sub)",
      "            if anchors and k in anchors:\n                self.anchor(x, v, *anchors[k], mn)\n"
      "            X[k] = x.numpy()[keep]; F[k] = np.array(fs.numpy()[0]) / sub; Ff[k] = en.numpy()[1] / sub\n        return dict(x=X, F=F, Ffloor=Ff, dt=dt, sub=sub)\n\n"
      "    def anchor(self, x, v, Rt, pt, m):\n"
      "        \"\"\"Re-place the body rigidly in the plane of the table: rotate about the vertical through its centre to the target yaw and shift it\n"
      "        horizontally to the target centre (data pose at the start of a poke). Deformation, tilt, height and stress history are kept.\"\"\"\n"
      "        X = x.numpy(); Vv = v.numpy(); c = (m[:, None] * X).sum(0) / m.sum(); A = ((X - c) * m[:, None]).T @ (self.V - (m[:, None] * self.V).sum(0) / m.sum())\n"
      "        U, _, Vt = np.linalg.svd(A); Rs = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt; dR = np.asarray(Rt) @ Rs.T\n"
      "        a = np.arctan2(dR[1, 0], dR[0, 0]); Rz = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])\n"
      "        Xn = (X - c) @ Rz.T + c; Xn[:, :2] += np.asarray(pt)[:2] - c[:2]\n"
      "        x.assign(wp.array(Xn, dtype=wp.vec3d, device=self.device)); v.assign(wp.array(Vv @ Rz.T, dtype=wp.vec3d, device=self.device))")]
for a, b in R:
    assert s.count(a) == 1, a; s = s.replace(a, b)
open("unified_sim.py", "w").write(s)
s = open("unified_run.py").read()
R = [('ap.add_argument("--device", default="cuda:0")', 'ap.add_argument("--device", default="cuda:0"); ap.add_argument("--anchor", type=int, default=0)'),
     ("mu_f=a.mu_f, wc=a.wc, settle=a.settle)", "mu_f=a.mu_f, wc=a.wc, settle=a.settle,\n                     anchors={i0 - f0: poses[p][:2] for p, (i0, _) in enumerate(runs) if p > 0} if a.anchor else None)")]
for a, b in R:
    assert s.count(a) == 1, a; s = s.replace(a, b)
open("unified_run.py", "w").write(s)
print("patched")
