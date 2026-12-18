#!/usr/bin/env bash
# usage: run_object.sh <PokeFlexObject> "<what it is>"
set -u
OBJ="$1"; HERE=~/r2s_pokeflex
source ~/.r2s_api.env
source ~/miniforge3/etc/profile.d/conda.sh; conda activate isaaclab3     # isaaclab.sh -p picks the active conda python
export PATH=~/miniforge3/envs/r2s/bin:$PATH                               # codex, node, ffmpeg
export REAL2SIM_SIM_RUNTIME=local REAL2SIM_ISAAC_PROFILE=6.2 REAL2SIM_ISAACLAB_ROOT=~/IsaacLab3
PY=~/miniforge3/envs/r2s/bin/python
cd ~/real2worlds2real/real2sim
RUN=$(ls -d $HERE/runs/$OBJ/*/ | tail -1)
$PY -m real2sim_harness resume "$RUN" --blender ~/blender/blender-4.5.15-linux-x64/blender --auth api-key --agent-timeout 2700
