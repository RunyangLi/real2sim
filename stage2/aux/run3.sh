cd ~/r2s_pokeflex/stage2
export PYTHONPATH=$HOME/r2s_pokeflex/phys:$HOME/r2s_pokeflex/stage1:$HOME/r2s_pokeflex/stage2
while pgrep -f run2b.sh > /dev/null; do sleep 10; done
T(){ s=$(date +%s); $PYN "$@" > "out/log_$(basename ${1%.py})_${2//[:\/]/-}.txt" 2>&1; rc=$?; echo "$* | $(( $(date +%s)-s )) s | rc=$rc | $(date +%H:%M)" >> out/timing.log; }
T s2_an.py conv
T s2_runs.py drops
T s2_runs.py foam
T s2_an.py drops
T s2_an.py foam
T s2_an.py d2tilt
