#!/bin/bash
# usage: s2_grid.sh CASE "S1 S2 .." "I1 I2 .." EDGE [KE]  (skips runs whose npz exists)
cd ~/newton_softbody_ds/code
PY=~/miniforge3/envs/nsd/bin/python
CASE=$1; KE=${5:-2e4}; SFX=""; [ "$KE" != "2e4" ] && SFX="_ke$KE"; [ -n "$NSD_SLOW" ] && [ "$CASE" = "drop" ] && SFX="${SFX}_a$NSD_SLOW"
for S in $2; do for I in $3; do
  T=${CASE}_S${S}_I${I}_e$4$SFX
  if [ -f ../logs/s2/$T.npz ]; then echo "skip $T"; continue; fi
  while true; do FREE=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F, '{print $2-$1}'); [ "$FREE" -gt 8000 ] && break; echo "wait gpu $FREE"; sleep 60; done
  NSD_KE=$KE $PY s2_run.py $CASE $S $I $4 2>&1 | grep -v "^Module\|^Warp\|^   " | tail -5
done; done
echo GRID_DONE $CASE
