#!/bin/bash
# M0.2-M0.4 test matrix (mpm_tests.py); one line per test in out/log_t1.txt, timing in out/timing.log
cd ~/r2s_pokeflex/mpm0; PY=~/miniforge3/envs/newton/bin/python; L=out/log_t1.txt
run() { $PY mpm_tests.py "$@" 2>&1 | grep -E "^(uni|cyc|shear|flight|vib|edrop|onset|rest|incline|hard|speed) |rror|Traceback" >> $L; }
for h in 6 4 3; do for c in 2 1; do run uni $h $c; run cyc $h $c; done; run shear $h; done
for h in 6 4 3; do run flight $h; run vib $h; for c in 2 1; do run edrop $h $c; done; done
for h in 6 4 3 2; do for c in 2 1; do for d in 0 0.25 0.5 0.75; do run onset $h $c $d; done; done; done
for h in 6 3; do for c in 2 1; do run incline $h $c; run hard $h $c; done; done
for h in 6 4 3; do for c in 2 1; do for d in 0 0.25 0.5 0.75; do run rest $h $c $d; done; done; done
echo T1_FINISHED >> $L
