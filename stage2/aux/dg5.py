import sys, os
S2 = os.path.expanduser("~/r2s_pokeflex/stage2"); sys.argv = ["s2_runs.py", "none"]; sys.path.insert(0, S2); os.chdir(S2)
import s2_runs as R
for k in (1.10e8, 1.15e8, 1.20e8):
    R.poke_T1p3("u9", "cal_u9_area_k%d" % int(k / 1e6), "runs_cal", cmode=1, kA=k)
