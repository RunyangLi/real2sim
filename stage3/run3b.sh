cd ~/r2s_pokeflex/stage3
PYN=/home/lirunyang/miniforge3/envs/newton/bin/python
t() { s=$(date +%s); "$@" > out/log_$(echo ${@:2} | tr ' /' '__' | cut -c1-40).txt 2>&1; rc=$?; echo "$* | $(( $(date +%s)-s )) s | rc=$rc | $(date +%H:%M)" >> out/timing.log; }
t $PYN s3_runs.py seg a3
t $PYN s3_runs.py 3b a3
for n in 1 2 3 4 5 8; do t $PYN s3_runs.py anc $n a3; done
t $PYN s3_runs.py grid mu2 1 a3
