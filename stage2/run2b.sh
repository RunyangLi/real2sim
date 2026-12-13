cd ~/r2s_pokeflex/stage2
export PYTHONPATH=$HOME/r2s_pokeflex/phys:$HOME/r2s_pokeflex/stage1:$HOME/r2s_pokeflex/stage2
T(){ s=$(date +%s); $PYN "$@" > "out/log_$(basename ${1%.py})_${2//[:\/]/-}.txt" 2>&1; rc=$?; echo "$* | $(( $(date +%s)-s )) s | rc=$rc | $(date +%H:%M)" >> out/timing.log; }
T s2_runs.py conv
T s2_runs.py block
T /tmp/d2s.py x
