#!/bin/bash
# vbd0 revision: F0 -> M -> F -> A -> scoring, unattended (user 12-10: run the loop through, report at the end). Every python process logs its PID to run/pids.txt.
cd ~/r2s_pokeflex/vbd0; PY=~/miniforge3/envs/newton/bin/python; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 V_PAR=2
echo -e "$$\t$(date '+%F %T')\tpipeline.sh" >> run/pids.txt
st() { echo "$(date '+%F %T') $*" >> run/pipeline.status; }
step() { local name=$1; shift; st "START $name"; "$PY" "$@" > "run/$name.log" 2>&1; local rc=$?; st "END $name rc=$rc"; $PY budget.py >> run/pipeline.status; return $rc; }
step f_setup f_setup.py || { st "f_setup failed: stop"; exit 1; }
step m1 m_run2.py m1 || { st "m1 failed: stop"; exit 1; }
step f_A f_run.py A
step f_C f_run.py C
step f_A_control f_run.py A control
for sc in A C; do for tier in clean noisy; do step m2_${sc}_${tier} m_run2.py m2 $sc $tier; done; done
step a_ping a_run.py ping
if grep -q "PING FAILED" run/a_ping.log; then st "LLM ping failed: A part stopped"; else
  for rep in 1 2 3; do for sc in A C; do
    if $PY budget.py 2.5 >> run/pipeline.status; then step a_${sc}_r${rep} a_run.py $sc $rep; else st "budget: skip a_${sc}_r${rep}"; fi
  done; done
fi
tags=""; for t in f_A f_C f_A_control a_A_r1 a_C_r1 a_A_r2 a_C_r2 a_A_r3 a_C_r3; do [ -f out/$t/result.json ] && tags="$tags $t"; done
step f_score f_score.py $tags
st "PIPELINE DONE"
