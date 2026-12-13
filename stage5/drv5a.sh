cd ~/r2s_pokeflex/stage5
$PYN /tmp/rep4.py > out/log_rep4.txt 2>&1
for L in 9 6 45 3; do cp out/spec_a5.json out/spec_a5L$L.json; done
for L in 9 6 45 3; do
  $PYN s5_runs.py take a5L$L 1 g4R${L}T1 > out/log_take_a5L$L.txt 2>&1
  ( $PYN s5_an.py arch5 a5L$L 1 > out/log_arch_a5L$L.txt 2>&1; $PYN s5_diag.py a5L$L 1 1 2 3 > out/log_diag_a5L$L.txt 2>&1 ) &
done
wait
$PYN s5_an.py table5a a5L9:9 a5L6:6 a5L45:45 a5L3:3 > out/log_table5a.txt 2>&1
echo DRV5A_FINISHED >> out/timing.log
