cd ~/r2s_pokeflex/stage3
PYN=/home/lirunyang/miniforge3/envs/newton/bin/python
t() { s=$(date +%s); "$@" > out/log_$(echo ${@:2} | tr ' /' '__' | cut -c1-40).txt 2>&1; rc=$?; echo "${@:2} | $(( $(date +%s)-s )) s | rc=$rc | $(date +%H:%M)" >> out/timing.log; }
t $PYN s3_runs.py drop gm
$PYN s3_an.py drops gm 2>&1 | grep -v -i warn > out/an_drop_gm.txt
$PYN s3_an.py dcv gm 2>&1 | grep -v -i warn > out/an_dcv_gm.txt
