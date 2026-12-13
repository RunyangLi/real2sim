"""Generates stage5/s5_var.py from stage4/s4_var.py (left untouched). Two changes in k_tets_v4 (pokes and drops):
1. Hysteresis bookkeeping. The float32 strain energy W of a tet at (or near) rest can round below 0. Stage 4 then divided by Wmax while it was
   still exactly 0 (0 / 0 -> NaN tangent -> NaN added mass -> NaN positions; seen in the stage 5 settles), or stored a negative Wmax, after which
   W / Wmax > 1 gave kappa > 1 without bound and a negative tangent (seen as blow-ups at the first poke frame on the 4.5 mm mesh). Now W is
   clamped at 0 for the bookkeeping (Wh = max(W, 0)) and Wmax <= 0 counts as loading (kappa = 1). For W >= 0 and Wmax > 0 every operation is the
   stage 4 one, bit for bit.
2. 5A.4 (a) only: an optional weak isotropic background W_b = mub / 2 (I1 - 3 - 2 ln J) added to the law stress (P_b = mub (F - F^-T), J floored
   at 0.05) and to the tangent used for mass scaling (mub (1 + 1 / s_min^2)). mub is the module value MUB[0], 0 unless a 5A.4 run sets it;
   with mub = 0 the branch is skipped and the kernel is change 1 alone."""
import os, hashlib
HOME = os.path.expanduser("~/r2s_pokeflex"); src = open(HOME + "/stage4/s4_var.py").read()
R = [("""            Wm = wmax[e]
            if W >= Wm:
                wmax[e] = W
            else:
                rr = wp.max(W / Wm, wp.float64(0.0))
""", """            Wm = wmax[e]
            Wh = wp.max(W, wp.float64(0.0))                                                              # stage 5 (gen_s5var.py): W < 0 clamped, Wmax <= 0 = loading
            if Wh >= Wm or Wm <= wp.float64(0.0):
                wmax[e] = Wh
            else:
                rr = Wh / Wm
""", 1), ("""                if W < wp.float64(0.02) * Wm:
                    wmax[e] = W
""", """                if Wh < wp.float64(0.02) * Wm:
                    wmax[e] = Wh
""", 1), ("""        psi = kp * W
        kte[e] = kt
""", """        psi = kp * W
        if mub > wp.float64(0.0):                                                                            # stage 5 (5A.4 a): weak isotropic background
            Jb = wp.max(J, wp.float64(0.05))
            Pe = Pe + mub * (F - C * (wp.float64(1.0) / Jb))
            psi = psi + wp.float64(0.5) * mub * (wp.dot(f0, f0) + wp.dot(f1, f1) + wp.dot(f2, f2) - wp.float64(3.0) - wp.float64(2.0) * wp.log(Jb))
            sm = wp.max(wp.min(s[0], wp.min(s[1], s[2])), wp.float64(0.05))
            kt = kt + mub * (wp.float64(1.0) + wp.float64(1.0) / (sm * sm))
        kte[e] = kt
""", 1), ("kap: wp.array(dtype=wp.float64)):", "kap: wp.array(dtype=wp.float64), mub: wp.float64):", 1),
     ('LA["wmax"], LA["kap"]], device=d)', 'LA["wmax"], LA["kap"], wp.float64(MUB[0])], device=d)', 2),
     ("wp.config.quiet = True\n", "wp.config.quiet = True\nMUB = [0.0]                                                                                             # stage 5: 5A.4 (a) background modulus (Pa)\n", 1)]
out = src
for old, new, n in R:
    assert out.count(old) == n, (old[:60], out.count(old))
    out = out.replace(old, new)
head = '"""Stage 5 variant module: stage4/s4_var.py with the changes listed in stage5/gen_s5var.py (diff: stage5_kernels.diff).\n'
assert out.startswith('"""Stage 4 variant module')
out = head + out[3:]
open(HOME + "/stage5/s5_var.py", "w").write(out)
print("s4_var", hashlib.md5(src.encode()).hexdigest()[:8], "-> s5_var", hashlib.md5(out.encode()).hexdigest()[:8])
