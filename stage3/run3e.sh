cd ~/r2s_pokeflex/stage3
PYN=/home/lirunyang/miniforge3/envs/newton/bin/python
t() { s=$(date +%s); "$@" > out/log_$(echo ${@:2} | tr ' /' '__' | cut -c1-40).txt 2>&1; rc=$?; echo "${@:2} | $(( $(date +%s)-s )) s | rc=$rc | $(date +%H:%M)" >> out/timing.log; }
while pgrep -f run3d2.sh > /dev/null; do sleep 10; done
$PYN mk_reg_t01.py > out/log_mk_reg_t01.txt 2>&1
t $PYN s3_runs.py reg final a3
for n in 1 2 3 4 5 8; do t $PYN s3_runs.py gridc t01 $n a3; done
t $PYN s3_an.py arch t01
$PYN s3_an.py cv c9b r8 t01 2>&1 | grep -v -i warn > out/an_cv_c9b_r8_t01.txt
