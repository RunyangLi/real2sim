#!/bin/bash
cd ~/r2s_pokeflex/mpm0
PY=~/miniforge3/envs/newton/bin/python
L=out/log_t5.txt
G="^mpm_take|FAILED|Error|Traceback"
while ! grep -q T4_FINISHED out/log_t4.txt 2>/dev/null; do sleep 5; done
for h in 6 4 3; do $PY mpm_take.py drop d$h $h 2 2>&1 | tee out/run_d$h.log | grep -E "$G" >> $L; done
$PY mpm_an.py drops d6 d4 d3 > out/log_an_drops.txt 2>&1
echo T5_FINISHED >> $L
