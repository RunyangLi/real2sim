cd ~/r2s_pokeflex/stage3
PYN=/home/lirunyang/miniforge3/envs/newton/bin/python
t() { s=$(date +%s); "$@" > out/log_$(echo ${@:2} | tr ' /' '__' | cut -c1-40).txt 2>&1; rc=$?; echo "${@:2} | $(( $(date +%s)-s )) s | rc=$rc | $(date +%H:%M)" >> out/timing.log; }
t $PYN s3_runs.py drop geo
$PYN s3_an.py drops geo 2>&1 | grep -v -i warn > out/an_drop_geo.txt
