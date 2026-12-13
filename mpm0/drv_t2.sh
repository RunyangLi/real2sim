#!/bin/bash
cd ~/r2s_pokeflex/mpm0
PY=~/miniforge3/envs/newton/bin/python
L=out/log_t2.txt
run() { $PY mpm_tests.py "$@" 2>&1 | grep -E "^(uni|cyc|shear|flight|vib|edrop|onset|rest|incline|hard) h|Error|Traceback" >> $L; }
for h in 6 4 3; do run uni $h 2; run cyc $h 2; run uni $h 1; run cyc $h 1; run shear $h; done
for h in 6 4 3; do run flight $h; run vib $h; run vib $h 0.99; run vib $h 0.998; run edrop $h 2; run edrop $h 1; done
for h in 6 4 3 2; do for c in 2 1; do for d in 0 0.25 0.5 0.75; do run onset $h $c $d; done; done; done
for h in 6 3; do for c in 2 1; do run incline $h $c; run hard $h $c; done; done
for h in 6 4 3; do for c in 2 1; do for d in 0 0.25 0.5 0.75; do run rest $h $c $d; done; done; done
echo T2_FINISHED >> $L
