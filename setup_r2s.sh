set -x
source ~/miniforge3/etc/profile.d/conda.sh
conda env list | grep -q '^r2s ' || conda create -y -n r2s -c conda-forge python=3.12 nodejs=22 ffmpeg
conda activate r2s
cd ~/real2worlds2real/real2sim
pip install -e '.[vision,video,fitting]' 2>&1 | tail -3
npm install -g @openai/codex 2>&1 | tail -3
codex --version
cd ~/blender
[ -d blender-4.5.15-linux-x64 ] || { wget -q -c https://download.blender.org/release/Blender4.5/blender-4.5.15-linux-x64.tar.xz && tar xf blender-4.5.15-linux-x64.tar.xz; }
~/blender/blender-4.5.15-linux-x64/blender --version | head -1
python -m real2sim_harness doctor --blender ~/blender/blender-4.5.15-linux-x64/blender
grep -n "extras\|^\[project.optional" -A12 ~/real2worlds2real/real2sim/pyproject.toml | head -40
find ~/pokeflex_work/data/3dPrintedBunny_T1 -maxdepth 3 | head -40
echo SETUP_DONE
