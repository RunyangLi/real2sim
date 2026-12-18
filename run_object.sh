#!/usr/bin/env bash
# usage: run_object.sh <PokeFlexObject> "<what it is>"
set -u
OBJ="$1"; DESC="$2"; HERE=~/r2s_pokeflex
source ~/.r2s_api.env
source ~/miniforge3/etc/profile.d/conda.sh; conda activate isaaclab3     # isaaclab.sh -p picks the active conda python
export PATH=~/miniforge3/envs/r2s/bin:$PATH                               # codex, node, ffmpeg
export REAL2SIM_SIM_RUNTIME=local REAL2SIM_ISAAC_PROFILE=6.2 REAL2SIM_ISAACLAB_ROOT=~/IsaacLab3
PY=~/miniforge3/envs/r2s/bin/python
[ -f $HERE/refs/$OBJ/rest_volucam0.jpg ] || $PY $HERE/prep_refs.py "$OBJ"
REFS=(); for f in $HERE/refs/$OBJ/rest_*.jpg $HERE/refs/$OBJ/poke_*.mp4; do REFS+=(--reference "$f"); done
cd ~/real2worlds2real/real2sim
$PY -m real2sim_harness generate "${REFS[@]}" --runs $HERE/runs/$OBJ \
  --blender ~/blender/blender-4.5.15-linux-x64/blender --auth api-key --model gpt-6.1-sol --cousins 0 \
  --objective "Real2sim twin of one object from the PokeFlex dataset: $DESC. The six rest_*.jpg stills are the SAME instant (before contact) seen by six fixed calibrated cameras around the object (volucam0/1, realsense0/1, kinect0/1); the two poke_*.mp4 videos show a robot pushing a transparent rod into it and the object deforming and recovering. Model only the object (not the green table, robot or rod) as one closed volumetric soft body at its rest shape, in metres, Z up, resting on the ground plane, with faithful proportions, surface detail and colours across all six views. It is an elastic solid: choose a soft-body representation and plausible elastic parameters, and check in simulation that it rests stably and that a local poke deforms it and it recovers as in the videos. State clearly which dimensions are estimated: no metric scale is supplied."
