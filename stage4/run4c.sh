cd ~/r2s_pokeflex/stage4
L=out/log_c.txt
while ! grep -q B3DONE out/log_b.txt 2>/dev/null; do sleep 20; done
CV=an4_cv4_b32_b02_bg42.json
$PYN s4_spec.py sr $CV >> $L 2>&1
if [ -f out/spec_sr.json ]; then $PYN s4_runs.py take sr 1 g4 >> $L 2>&1; $PYN s4_an.py arch4 sr >> $L 2>&1; fi
python3 -c "import json;S=json.load(open('out/$CV'));b=S['best_all'];cd=dict(S['cands'][b]['cand']);cd['hmu']*=S['cands'][b]['c'];cd.pop('c_pass1',None);cd['tag']='m45';json.dump(dict(cands=[cd],best=b),open('out/spec_m45.json','w'),indent=1)"
$PYN s4_runs.py take m45 1 g4r45 >> $L 2>&1; $PYN s4_an.py arch4 m45 >> $L 2>&1; echo SENSDONE >> $L
$PYN s4_spec.py c1 $CV >> $L 2>&1; $PYN s4_runs.py drop c1 >> $L 2>&1
$PYN s4_drop.py drops c1 > out/an_c1.txt 2>&1; $PYN s4_drop.py g1 c1 >> out/an_c1.txt 2>&1; echo C1DONE >> $L
$PYN s4_spec.py c1t $CV >> $L 2>&1
G1=$(python3 -c "import json;print(json.load(open('out/an4_g1_c1.json'))['best']['g1'])")
if [ "$G1" != "0.4" ]; then $PYN s4_runs.py take c1t 1 g4 >> $L 2>&1; $PYN s4_an.py arch4 c1t >> $L 2>&1; fi
$PYN s4_spec.py ens $CV >> $L 2>&1; $PYN s4_runs.py drop ens >> $L 2>&1
$PYN s4_drop.py drops ens > out/an_ens.txt 2>&1; $PYN s4_drop.py ens ens >> out/an_ens.txt 2>&1
echo CDONE >> $L
