cd ~/r2s_pokeflex/stage3
PYN=/home/lirunyang/miniforge3/envs/newton/bin/python
for v in a7 a5 a3 a0 a2 a1 a6 a4 a8; do s=$(date +%s); $PYN s3_runs.py 3a $v > out/log_3a_$v.txt 2>&1; rc=$?; echo "3a $v | $(( $(date +%s)-s )) s | rc=$rc | $(date +%H:%M)" >> out/timing.log; done
