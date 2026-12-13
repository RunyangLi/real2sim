cd ~/r2s_pokeflex/stage5
$PYN s5_runs.py reg5 dbgM1 1 g4R6T1 3 > out/log_reg5b.txt 2>&1
for L in 9 6 45 3; do
  $PYN s5_runs.py take a5L$L 1 g4R${L}T1 > out/log_take_a5L$L.txt 2>&1
  ( $PYN s5_an.py arch5 a5L$L 1 > out/log_arch_a5L$L.txt 2>&1; $PYN s5_diag.py a5L$L 1 3 > out/log_diag_a5L$L.txt 2>&1 ) &
done
wait
$PYN s5_an.py table5a a5L9:9 a5L6:6 a5L45:45 a5L3:3 > out/log_table5a.txt 2>&1
echo DRV5A2_FINISHED >> out/timing.log
