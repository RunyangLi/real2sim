cd ~/r2s_pokeflex/stage4
L=out/log_c.txt; CV=an4_cv4_b32_b02_bg42.json
echo "ensemble at the operative g1" >> $L
$PYN s4_spec.py ens $CV >> $L 2>&1
for k in 0 1 2; do $PYN s4_runs.py drop ens $k 3 >> out/log_e_p$k.txt 2>&1 & done; wait
$PYN s4_drop.py drops ens > out/an_ens.txt 2>&1; $PYN s4_drop.py ens ens >> out/an_ens.txt 2>&1
$PYN s4_fig.py drops c1 ens >> $L 2>&1
echo ENS2DONE >> $L
