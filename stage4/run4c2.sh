cd ~/r2s_pokeflex/stage4
L=out/log_c.txt; CV=an4_cv4_b32_b02_bg42.json
echo "4C rerun after the NREC_D import fix" >> $L
$PYN s4_spec.py c1 $CV >> $L 2>&1
for k in 0 1 2; do $PYN s4_runs.py drop c1 $k 3 >> out/log_c_p$k.txt 2>&1 & done; wait
$PYN s4_drop.py drops c1 > out/an_c1.txt 2>&1; $PYN s4_drop.py g1 c1 >> out/an_c1.txt 2>&1; echo C1DONE >> $L
