cd ~/r2s_pokeflex/stage2
export PYTHONPATH=$HOME/r2s_pokeflex/phys:$HOME/r2s_pokeflex/stage1:$HOME/r2s_pokeflex/stage2
while pgrep -f run3.sh > /dev/null; do sleep 10; done
s=$(date +%s); $PYN /tmp/fd.py > out/log_fd.txt 2>&1; echo "2c4 foamdrop | $(( $(date +%s)-s )) s | rc=$? | $(date +%H:%M)" >> out/timing.log
s=$(date +%s); $PYN s2_an.py foamdrop > out/log_an_fd.txt 2>&1; echo "s2_an.py foamdrop | $(( $(date +%s)-s )) s | $(date +%H:%M)" >> out/timing.log
$PYN /tmp/cur.py > out/log_cur.txt 2>&1
