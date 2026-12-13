cd ~/r2s_pokeflex/stage2
export PYTHONPATH=$HOME/r2s_pokeflex/phys:$HOME/r2s_pokeflex/stage1:$HOME/r2s_pokeflex/stage2
T(){ s=$(date +%s); $PYN "$@" > "out/log_${1%.py}_${2//[:\/]/-}.txt" 2>&1; rc=$?; echo "$* | $(( $(date +%s)-s )) s | rc=$rc | $(date +%H:%M)" >> out/timing.log; }
T s2_runs.py verify
T s2_test.py cuda:0 $HOME/r2s_pokeflex/phys/takes/dice_mesh_u9.npz
T s2_runs.py cal
T s2_runs.py conv
T s2_runs.py block
