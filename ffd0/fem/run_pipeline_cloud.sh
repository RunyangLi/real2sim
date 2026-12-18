#!/usr/bin/env bash
# 云电脑上并行跑“整套流程”：5 个 neo-Hookean 物体 × 2 种视频（数据集 / 孪生）× 4 种设置 = 40 个进程，每个进程绑 1 个核。
#   sam3d none   SAM 3D 几何不动，只辨识物理（E、ν、初速度）
#   sam3d scale  + 整体尺度（原代码的 scene scale）
#   sam3d ffd    + 尺度 + FFD（几何和物理一起求敏度）
#   gt none      真值几何，只辨识物理（“几何已知”的参照）
# 需要：conda 环境 fem；~/vx/out/fem_inputs（make_fem_inputs.py 的输出）；~/vx/out/ffd_sam3d（静态实验的输出，含 SAM 3D 初始几何）。
set -u
source ~/miniforge3/etc/profile.d/conda.sh
conda activate fem
cd "$(dirname "$0")"
INP=${INP:-$HOME/vx/out/fem_inputs}
INIT=${INIT:-$HOME/vx/out/ffd_sam3d}
OUT=${OUT:-$HOME/vx/out/fem_pipeline}
OBJS=${OBJS:-"neohookean__BIRD_RATTLE neohookean__CHICKEN_NESTING neohookean__PEEKABOO_ROLLER neohookean__TWISTED_PUZZLE neohookean__WHALE_WHISTLE_6PCS_SET"}
VIDEOS=${VIDEOS:-"dataset twin"}
EXTRA=${EXTRA:-}
i=${CORE0:-0}
mkdir -p "$OUT/logs"
rm -f "$OUT/all_done.flag"
for o in $OBJS; do
  for video in $VIDEOS; do
    for cfg in "sam3d none" "sam3d scale" "sam3d ffd" "gt none"; do
      set -- $cfg
      nohup taskset -c $i python run_fem_pipeline.py --inp "$INP/$o" --init_ply "$INIT/monophysics__$o/init_aligned_world.ply" \
        --video $video --geom $1 --opt_geom $2 --out "$OUT" $EXTRA > "$OUT/logs/${o}__${video}__$1_$2.log" 2>&1 &
      i=$((i+1))
    done
  done
done
wait
echo "$(date '+%F %T') ALL_DONE" > "$OUT/all_done.flag"
