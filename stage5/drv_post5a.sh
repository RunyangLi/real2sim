cd ~/r2s_pokeflex/stage5
while ! grep -q DRV5A2_FINISHED out/timing.log; do sleep 30; done
for nm in a54bgL9 a54bgL45 a54rfL9 a54rfL45 a53L9 a53L45 b5L9 b5L45; do cp out/spec_dbgM1.json out/spec_$nm.json; done
MUBF=0.02 $PYN s5_runs.py take a54bgL9 1 g4R9T1 > out/log_take_a54bgL9.txt 2>&1
RF_MM=1 $PYN s5_runs.py take a54rfL9 1 g4R9T1 > out/log_take_a54rfL9.txt 2>&1
$PYN s5_runs.py take a53L9 8 g4 > out/log_take_a53L9.txt 2>&1
$PYN s5_runs.py take b5L9 1 g5 > out/log_take_b5L9.txt 2>&1
$PYN s5_runs.py drop5 d51a > out/log_drop_d51a.txt 2>&1
$PYN s5_drop.py drops d51a > out/log_an_d51a.txt 2>&1; $PYN s5_drop.py contact d51a > out/log_contact_d51a.txt 2>&1
P=$($PYN s5_d5judge.py land | tail -n 1); $PYN s5_runs.py meshpt g5 D1edge $P > out/log_meshpt.txt 2>&1
$PYN s5_dspec.py d51b g5_D1edge 8 > out/log_dspec_d51b.txt 2>&1; $PYN s5_runs.py drop5 d51b > out/log_drop_d51b.txt 2>&1
$PYN s5_drop.py drops d51b > out/log_an_d51b.txt 2>&1; $PYN s5_d5judge.py judge > out/log_judge_d51.txt 2>&1
for nm in a54bgL9 a54rfL9 b5L9; do $PYN s5_an.py arch5 $nm 1 > out/log_arch_$nm.txt 2>&1 & done
$PYN s5_an.py arch5 a53L9 8 > out/log_arch_a53L9.txt 2>&1 &
MUBF=0.02 $PYN s5_runs.py take a54bgL45 1 g4R45T1 > out/log_take_a54bgL45.txt 2>&1
RF_MM=1 $PYN s5_runs.py take a54rfL45 1 g4R45T1 > out/log_take_a54rfL45.txt 2>&1
$PYN s5_runs.py take a53L45 8 g4R45T8 > out/log_take_a53L45.txt 2>&1
$PYN s5_runs.py take b5L45 1 g5R45T1 > out/log_take_b5L45.txt 2>&1
for nm in a54bgL45 a54rfL45 b5L45; do $PYN s5_an.py arch5 $nm 1 > out/log_arch_$nm.txt 2>&1 & done
$PYN s5_an.py arch5 a53L45 8 > out/log_arch_a53L45.txt 2>&1 &
CAP=$($PYN -c "import json;print(json.load(open('out/d51_judge.json'))['setting']['sub_cap'])")
$PYN s5_dspec.py d52 $CAP > out/log_dspec_d52.txt 2>&1; $PYN s5_runs.py drop5 d52 > out/log_drop_d52.txt 2>&1
$PYN s5_drop.py drops d52 > out/log_an_d52.txt 2>&1; $PYN s5_drop.py contact d52 > out/log_contact_d52.txt 2>&1
wait
echo POST5A_FINISHED >> out/timing.log
