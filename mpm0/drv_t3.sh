#!/bin/bash
cd ~/r2s_pokeflex/mpm0
PY=~/miniforge3/envs/newton/bin/python
L=out/log_t3.txt
G="^mpm_take|^speed|FAILED|Error|Traceback"
while ! grep -q T2_FINISHED out/log_t2.txt; do sleep 5; done
for a in "12 1" "12 4" "12 8" "6 1" "6 2" "6 8" "4 1" "4 2" "3 1" "2 1"; do $PY mpm_tests.py speed $a 2>&1 | grep -E "$G" >> $L; done
for h in 6 4 3; do $PY mpm_take.py take m$h 1 $h 2 2>&1 | tee out/run_m$h.log | grep -E "$G" >> $L; done
$PY mpm_take.py take m4p27 1 4 2 3 2>&1 | tee out/run_m4p27.log | grep -E "$G" >> $L
for h in 6 4 3; do $PY mpm_take.py drop d$h $h 2 2>&1 | tee out/run_d$h.log | grep -E "$G" >> $L; done
NR=$($PY -c "import numpy as np; Z=np.load('out/tk_m6_T1.npz'); j=list(Z['pnum']).index(1); print(int(Z['runs'][j][1])-int(Z['f0'])+4)")
EST=$($PY -c "import json; d=json.load(open('out/t_speed_h2_n1_p2.json')); print(int((0.2+$NR/30.0)/d['dt']*d['ms_per_step']/1000))")
echo "2 mm estimate: NRUN $NR, $EST s" >> $L
if [ "$EST" -lt 2400 ]; then $PY mpm_take.py take m2 1 2 2 2 0.3 $NR 2>&1 | tee out/run_m2.log | grep -E "$G" >> $L; else echo "2 mm skipped" >> $L; fi
ARGS=""; for n in m6 m4 m3 m4p27 m2; do [ -f out/tk_${n}_T1.npz ] && ARGS="$ARGS $n:$n"; done
$PY mpm_an.py takes 1 $ARGS > out/log_an_T1.txt 2>&1
$PY mpm_an.py drops d6 d4 d3 > out/log_an_drops.txt 2>&1
echo T3_FINISHED >> $L
