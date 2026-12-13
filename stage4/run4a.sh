cd ~/r2s_pokeflex/stage4
$PYN s4_runs.py mesh > out/log_mesh.txt 2>&1
$PYN s4_runs.py reg41 > out/log_reg41.txt 2>&1; $PYN s4_an.py reg41 > out/log_an_reg41.txt 2>&1
for n in 1 2 3 4 5 8; do $PYN s4_runs.py take bg4 $n g4 >> out/log_base.txt 2>&1; $PYN s4_runs.py take bu9 $n u9 >> out/log_base.txt 2>&1; done
$PYN s4_an.py arch4 bg4 bu9 >> out/log_base.txt 2>&1; $PYN s4_an.py c bg4 >> out/log_base.txt 2>&1; $PYN s4_an.py c bu9 >> out/log_base.txt 2>&1
for n in 1 2 3 4 5 8; do $PYN s4_runs.py take bg42 $n g4 >> out/log_base.txt 2>&1; $PYN s4_runs.py take bu92 $n u9 >> out/log_base.txt 2>&1; done
$PYN s4_an.py arch4 bg42 bu92 >> out/log_base.txt 2>&1; $PYN s4_an.py screen bg42 > out/an_bg42.txt 2>&1; $PYN s4_an.py screen bu92 > out/an_bu92.txt 2>&1
echo ALLDONE >> out/log_base.txt
