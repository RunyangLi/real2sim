cd ~/r2s_pokeflex/stage4
L=out/log_c.txt; CV=an4_cv4_b32_b02_bg42.json
while ! grep -q C1DONE $L 2>/dev/null; do sleep 15; done
$PYN s4_spec.py c1t $CV >> $L 2>&1
G1=$(python3 -c "import json;print(json.load(open('out/an4_g1_c1.json'))['best']['g1'])")
$PYN s4_spec.py ens $CV >> $L 2>&1
if [ "$G1" != "0.4" ]; then $PYN s4_runs.py take c1t 1 g4 >> $L 2>&1 & fi
for k in 0 1 2; do $PYN s4_runs.py drop ens $k 3 >> out/log_e_p$k.txt 2>&1 & done; wait
if [ "$G1" != "0.4" ]; then $PYN s4_an.py arch4 c1t >> $L 2>&1; TK=1 $PYN s4_an.py screen c1t b32 > out/an_c1t.txt 2>&1; fi
$PYN s4_drop.py drops ens > out/an_ens.txt 2>&1; $PYN s4_drop.py ens ens >> out/an_ens.txt 2>&1
$PYN s4_fig.py drops c1 ens >> $L 2>&1
echo ENSDONE >> $L
