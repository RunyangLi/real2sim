cd ~/r2s_pokeflex/stage4
L=out/log_b.txt
while ! grep -q ALLDONE out/log_base.txt 2>/dev/null; do sleep 20; done
two() {
  nm=$1; shift
  for n in "$@"; do $PYN s4_runs.py take $nm $n g4 >> $L 2>&1; done
  $PYN s4_an.py arch4 $nm >> $L 2>&1; $PYN s4_an.py c $nm >> $L 2>&1
  for n in "$@"; do $PYN s4_runs.py take ${nm}2 $n g4 >> $L 2>&1; done
  $PYN s4_an.py arch4 ${nm}2 >> $L 2>&1
}
$PYN s4_spec.py b0 >> $L 2>&1; two b0 1 2 3 4 5 8
$PYN s4_an.py screen b02 bg42 > out/an_b0.txt 2>&1; echo B0DONE >> $L
$PYN s4_spec.py b1 >> $L 2>&1; two b1 1 8
TK=1,8 $PYN s4_an.py screen b12 bg42 b02 > out/an_b1.txt 2>&1; echo B1DONE >> $L
$PYN s4_spec.py b2 >> $L 2>&1; two b2 1 8
TK=1,8 $PYN s4_an.py screen b22 bg42 b12 > out/an_b2.txt 2>&1; echo B2DONE >> $L
$PYN s4_spec.py b3 >> $L 2>&1; two b3 1 2 3 4 5 8
TG=$(python3 -c "import json;s=json.load(open('out/spec_b3.json'));print(','.join([c['tag'] for c in s['cands']]+s['refs']))")
TAGS=$TG $PYN s4_an.py cv4 b32 b02 bg42 > out/an_b3.txt 2>&1; echo B3DONE >> $L
