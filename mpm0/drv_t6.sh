#!/bin/bash
cd ~/r2s_pokeflex/mpm0
PY=~/miniforge3/envs/newton/bin/python
$PY -c "
import sys; sys.argv = ['x', 'none']
import mpm_take as T, mpm_tests as MT
MT.MAT['sp'] = 4784.842832679816
for h in (6, 4, 3):
    T.run_drop('e%d' % h, 1e-3 * h, g1s=(0.20,))
" 2>&1 | grep -E "^mpm_take|Error|Traceback" >> out/log_t6.txt
$PY mpm_an.py drops d6 d4 d3 e6 e4 e3 > out/log_an_drops.txt 2>&1
echo T6_FINISHED >> out/log_t6.txt
