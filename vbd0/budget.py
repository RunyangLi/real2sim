"""Own GPU process time so far (s) = forwards in run/gpu.log + the VBD runs before it (9500 s, from the progress doc). python budget.py [MIN_LEFT_H] -> exit 1 if less than MIN_LEFT_H hours of the 36 h are left."""
import os, sys
A0 = os.path.expanduser("~/r2s_pokeflex/vbd0"); s = 0.0
for l in open(A0 + "/run/gpu.log"):
    p = l.split("\t")
    if len(p) > 3 and p[1] == "run":
        s += float(p[3])
used = s + 9500.0; left = 36 * 3600 - used; print(f"own process time {used / 3600:.2f} h, left {left / 3600:.2f} h")
sys.exit(1 if len(sys.argv) > 1 and left < float(sys.argv[1]) * 3600 else 0)
