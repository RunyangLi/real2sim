#!/bin/bash
# render the demo segments (smoke/demo) whose path contains $1, then one showcase video per segment into smoke/show/
cd ~/newton_softbody_ds/code; D=$HOME/newton_softbody_ds/smoke/${2:-demo}; PY=~/miniforge3/envs/nsd/bin/python
mkdir -p ../smoke/show
find $D -name sim.h5 -path "*/$1/*" | xargs -n1 dirname | sort > /tmp/segs_${2:-demo}_$1.txt
cat /tmp/segs_${2:-demo}_$1.txt
$PY render_group.py --data $D --segs /tmp/segs_${2:-demo}_$1.txt --batch 6
for s in $(cat /tmp/segs_${2:-demo}_$1.txt); do
  $PY showcase.py $s ../smoke/show/${2:-demo}_$1_$(basename $s).mp4 --data $D 2>&1 | grep SHOWCASE
done
echo DEMO_RENDER_DONE $1
