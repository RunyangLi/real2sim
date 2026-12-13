#!/bin/bash
cd ~/r2s_pokeflex/mpm0
PY=~/miniforge3/envs/newton/bin/python
L=out/log_t4.txt
G="^mpm_take|^diag|^   under|FAILED|Error|Traceback"
while ! grep -q T3_FINISHED out/log_t3.txt; do sleep 5; done
for h in 4 3; do $PY mpm_take.py take m$h 8 $h 2 2>&1 | tee out/run_m${h}_T8.log | grep -E "$G" >> $L; done
$PY mpm_an.py takes 8 m4:m4 m3:m3 > out/log_an_T8.txt 2>&1
for h in 4 3; do $PY mpm_diag.py dg$h $h 1 2>&1 | grep -E "$G" >> $L; done
$PY mpm_an.py untouched > out/log_untouched.txt 2>&1
echo T4_FINISHED >> $L
