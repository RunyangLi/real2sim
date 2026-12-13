cd ~/r2s_pokeflex/stage5
$PYN s5_dspec.py d52pre 8 > out/log_dspec_d52pre.txt 2>&1
$PYN s5_runs.py drop5 d52pre > out/log_drop_d52pre.txt 2>&1
$PYN s5_drop.py drops d52pre > out/log_an_d52pre.txt 2>&1; $PYN s5_drop.py contact d52pre > out/log_contact_d52pre.txt 2>&1
for k in s4 g5; do
  P=$($PYN -c "import json;c=json.load(open('out/an5_contact_d52pre.json'))['runs']['d52pre_D2_start_$k']['first'];print(' '.join('%.1f'%v for v in c['body_mm']))")
  $PYN s5_runs.py meshpt g5 D2$k $P > out/log_meshpt_D2$k.txt 2>&1
done
echo '{"s4": "g5_D2s4", "g5": "g5_D2g5"}' > out/d52_meshes.json
echo D52PRE_DONE >> out/timing.log
