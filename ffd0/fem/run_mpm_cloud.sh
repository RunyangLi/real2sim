#!/usr/bin/env bash
# 云电脑上跑 MPM 版和光流版（都用数据集视频，5 个 neo-Hookean 物体）：
#   mpm_sil    MPM，只用轮廓          真值几何 / SAM 3D + 尺度 + FFD
#   mpm_flow   MPM，轮廓 + 光流       同上
#   fem_flow   FEM，轮廓 + 光流       四种设置（和之前只用轮廓的 FEM 结果对照）
# MPM 每个进程用 THREADS 个核（默认 3），FEM 每个进程 1 个核。
# 需要：conda 环境 fem（另装 taichi、opencv-python-headless）；~/vx/out/fem_inputs（含 images/）；~/vx/out/ffd_sam3d。
set -u
source ~/miniforge3/etc/profile.d/conda.sh
conda activate fem
cd "$(dirname "$0")"
INP=${INP:-$HOME/vx/out/fem_inputs}
INIT=${INIT:-$HOME/vx/out/ffd_sam3d}
OUT=${OUT:-$HOME/vx/out/mpm_pipeline}
OBJS=${OBJS:-"neohookean__BIRD_RATTLE neohookean__CHICKEN_NESTING neohookean__PEEKABOO_ROLLER neohookean__TWISTED_PUZZLE neohookean__WHALE_WHISTLE_6PCS_SET"}
THREADS=${THREADS:-3}
MAXMIN=${MAXMIN:-80}
NPART=${NPART:-8000}
export JAX_PLATFORMS=cpu
rm -f "$OUT/all_done.flag"
i=0
for o in $OBJS; do
  for flow in none dis; do
    d=$OUT/mpm_sil; [ $flow = dis ] && d=$OUT/mpm_flow
    mkdir -p "$d/logs"
    for cfg in "gt none" "sam3d ffd"; do
      set -- $cfg
      MPM_THREADS=$THREADS nohup taskset -c $i-$((i+THREADS-1)) python run_fem_pipeline.py --sim mpm --flow $flow --n_particles $NPART \
        --inp "$INP/$o" --init_ply "$INIT/monophysics__$o/init_aligned_world.ply" --video dataset --geom $1 --opt_geom $2 \
        --max_minutes $MAXMIN --out "$d" > "$d/logs/${o}__dataset__$1_$2.log" 2>&1 &
      i=$((i+THREADS))
    done
  done
done
j=0
mkdir -p "$OUT/fem_flow/logs"
for o in $OBJS; do
  for cfg in "sam3d none" "sam3d scale" "sam3d ffd" "gt none"; do
    set -- $cfg
    nohup taskset -c $j python run_fem_pipeline.py --sim fem --flow dis \
      --inp "$INP/$o" --init_ply "$INIT/monophysics__$o/init_aligned_world.ply" --video dataset --geom $1 --opt_geom $2 \
      --max_minutes 45 --out "$OUT/fem_flow" > "$OUT/fem_flow/logs/${o}__dataset__$1_$2.log" 2>&1 &
    j=$((j+3))
  done
done
wait
echo "$(date '+%F %T') ALL_DONE" > "$OUT/all_done.flag"
