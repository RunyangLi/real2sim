cd ~/r2s_pokeflex/stage3
PYN=/home/lirunyang/miniforge3/envs/newton/bin/python
t() { s=$(date +%s); "$@" > out/log_$(echo ${@:2} | tr ' /' '__' | cut -c1-40).txt 2>&1; rc=$?; echo "${@:2} | $(( $(date +%s)-s )) s | rc=$rc | $(date +%H:%M)" >> out/timing.log; }
while pgrep -f run3c1.sh > /dev/null; do sleep 5; done
t $PYN s3_runs.py gridc c9 5 a3
t $PYN s3_runs.py gridc c9 8 a3
t $PYN s3_an.py arch c9
$PYN s3_an.py cv c9 2>&1 | grep -v -i warn > out/an_cv_c9.txt
