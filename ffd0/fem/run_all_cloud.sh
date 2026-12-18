#!/usr/bin/env bash
# 云电脑上并行跑全部 FEM 实验：9 个 MonoPhysics 物体 ×（真实 SAM 3D 初始 + 2 个人为误差种子）= 27 个进程。
# 需要：conda 环境 fem（python 3.11 + jax scipy pillow pandas matplotlib），以及 ~/vx/out/ffd_sam3d/（静态实验的输出，含真值表面）。
set -u
source ~/miniforge3/etc/profile.d/conda.sh
conda activate fem
cd "$(dirname "$0")"
SRC=${SRC:-$HOME/vx/out/ffd_sam3d}
OUT=${OUT:-$HOME/vx/out/fem}
INTR=../results/sam3d/init_preview/intrinsics.json
EXTRA=${EXTRA:-}
mkdir -p "$OUT/logs"
rm -f "$OUT/all_done.flag"
i=0
run() {  # 每个进程绑 2 个核，免得 27 个进程互相抢线程
  local log=$1; shift
  nohup taskset -c $((2*i)),$((2*i+1)) python run_fem_geometry.py "$@" --intrinsics $INTR --out "$OUT" $EXTRA > "$log" 2>&1 &
  i=$((i+1))
}
for d in "$SRC"/monophysics__*; do
  n=$(basename "$d")
  run "$OUT/logs/${n}__sam3d.log" --obj_dir "$d" --mode sam3d
  for seed in 0 1; do
    run "$OUT/logs/${n}__synth_seed${seed}.log" --obj_dir "$d" --mode synth --seed $seed
  done
done
wait
echo "$(date '+%F %T') ALL_DONE" > "$OUT/all_done.flag"
