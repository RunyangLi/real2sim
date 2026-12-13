cd ~/r2s_pokeflex/stage3
PYN=/home/lirunyang/miniforge3/envs/newton/bin/python
t() { s=$(date +%s); "$@" > out/log_$(echo ${@:2} | tr ' /' '__' | cut -c1-40).txt 2>&1; rc=$?; echo "${@:2} | $(( $(date +%s)-s )) s | rc=$rc | $(date +%H:%M)" >> out/timing.log; }
while pgrep -f run3c1.sh > /dev/null; do sleep 10; done
t $PYN s3_an.py arch c9
$PYN s3_an.py cv c9 2>&1 | grep -v -i warn > out/an_cv_c9.txt
$PYN - << 'PYEOF'
import json
cv = json.load(open("out/an_cv_c9.json")); src = json.load(open("out/grid_c9.json"))
cands = [dict(c, hmu=c["hmu"] * cv["cands"][c["tag"]]["c"]) for c in src["cands"]]
json.dump(dict(cands=cands, note="pass 2: hmu = c(pass 1, all takes) * 28909.2 Pa"), open("out/grid_c9b.json", "w"), indent=1)
PYEOF
for n in 1 2 3 4 5 8; do t $PYN s3_runs.py gridc c9b $n a3; done
t $PYN s3_an.py arch c9b
$PYN s3_an.py cv c9b 2>&1 | grep -v -i warn > out/an_cv_c9b.txt
