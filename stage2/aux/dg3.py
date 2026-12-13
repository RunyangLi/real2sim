import sys, os
S2 = os.path.expanduser("~/r2s_pokeflex/stage2"); sys.argv = ["s2_runs.py", "none"]; sys.path.insert(0, S2); os.chdir(S2)
import s2_runs as R
R.poke_T1p3("u9", "cal_u9_prod_dtA", "runs_cal", dt=2.2045855379188712e-05)
R.poke_T1p3("u9", "cal_u9_area_pk", "runs_cal", cmode=1, kA=1.77e8)
R.poke_T1p3("u9", "cal_u9_area_fw", "runs_cal", cmode=1, kA=1.27e8)
