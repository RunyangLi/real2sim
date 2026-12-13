"""Makes vbd0/v_s4var_sm.py: a copy of the constitutive variant module the forward uses (R4.S4V after importing s5_runs) with the hysteresis reset changed from the hard
threshold (W < 0.02 Wmax -> Wmax = W) to a smooth transition between 0.01 and 0.03 Wmax. The read-only source is only read."""
import os, sys, inspect
HOME = os.path.expanduser("~/r2s_pokeflex"); _argv = sys.argv; sys.argv = ["s5_runs.py", "none"]; sys.path[:0] = [HOME + "/stage5"]
import s5_runs as S5
sys.argv = _argv; src = inspect.getsourcefile(S5.R4.S4V); s = open(src).read()
old = """                if Wh < wp.float64(0.02) * Wm:
                    wmax[e] = Wh
"""
new = """                if Wh < wp.float64(0.03) * Wm:
                    tsm = wp.clamp((Wh / Wm - wp.float64(0.01)) / wp.float64(0.02), wp.float64(0.0), wp.float64(1.0))
                    wmax[e] = Wh + (Wm - Wh) * tsm * tsm * (wp.float64(3.0) - wp.float64(2.0) * tsm)
"""
print("source", src, "occurrences", s.count(old)); assert s.count(old) == 1
open(HOME + "/vbd0/v_s4var_sm.py", "w").write(s.replace(old, new)); print("written", HOME + "/vbd0/v_s4var_sm.py", len(s))
