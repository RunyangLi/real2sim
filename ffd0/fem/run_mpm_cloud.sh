#!/usr/bin/env bash
# 云电脑上跑 MPM 版和光流版（5 个 neo-Hookean 物体）：
#   mpm_sil    MPM，只用轮廓        数据集视频：真值几何 / SAM 3D + 尺度 + FFD；孪生视频：真值几何
#   mpm_flow   MPM，轮廓 + 光流     同上（数据集视频用 DIS 光流，孪生视频用真值轨迹算的光流）
#   fem_flow   FEM，轮廓 + 光流     数据集视频（和之前只用轮廓的 FEM 结果对照）
# 每个进程绑在自己的核上，核不重叠：MPM 每个进程 THREADS 个核（可用 THREADS_PER_OBJ 按物体改），FEM 每个进程 1 个核。
# GPU_OBJS 里列出的物体的 MPM 进程改用 GPU（MPM_ARCH=cuda）。
# 先跑一次 setup_mpm_cloud.sh（装 taichi、opencv，拷 RGB 帧）。需要 ~/vx/out/fem_inputs 和 ~/vx/out/ffd_sam3d。
set -u
source ~/miniforge3/etc/profile.d/conda.sh
conda activate fem
cd "$(dirname "$0")"
INP=${INP:-$HOME/vx/out/fem_inputs}
INIT=${INIT:-$HOME/vx/out/ffd_sam3d}
OUT=${OUT:-$HOME/vx/out/mpm_pipeline}
OBJS=${OBJS:-"neohookean__BIRD_RATTLE neohookean__CHICKEN_NESTING neohookean__PEEKABOO_ROLLER neohookean__TWISTED_PUZZLE neohookean__WHALE_WHISTLE_6PCS_SET"}
THREADS=${THREADS:-2}
declare -A TH
for kv in ${THREADS_PER_OBJ:-}; do TH[${kv%%=*}]=${kv##*=}; done      # 例如 "neohookean__BIRD_RATTLE=3 neohookean__CHICKEN_NESTING=1"
MAXMIN=${MAXMIN:-100}
NPART=${NPART:-8000}
GPU_OBJS=${GPU_OBJS:-}
MPM_CFGS=${MPM_CFGS:-"dataset:gt:none dataset:sam3d:ffd twin:gt:none"}
FEM_CFGS=${FEM_CFGS:-"gt:none sam3d:ffd"}
FEM_MAXMIN=${FEM_MAXMIN:-45}
export MPM_CFL=${MPM_CFL:-0.8}
export JAX_PLATFORMS=cpu
mkdir -p "$OUT"
rm -f "$OUT/all_done.flag"
i=${FIRST_CORE:-0}
for o in $OBJS; do
  th=${TH[$o]:-$THREADS}
  arch=cpu; case " $GPU_OBJS " in *" $o "*) arch=cuda;; esac
  for cfg in $MPM_CFGS; do
    IFS=: read -r video geom opt <<< "$cfg"
    for flow in none dis; do
      d=$OUT/mpm_sil; [ $flow = dis ] && d=$OUT/mpm_flow
      mkdir -p "$d/logs"
      MPM_ARCH=$arch MPM_THREADS=$th nohup taskset -c $i-$((i+th-1)) python run_fem_pipeline.py --sim mpm --flow $flow --n_particles $NPART \
        --inp "$INP/$o" --init_ply "$INIT/monophysics__$o/init_aligned_world.ply" --video $video --geom $geom --opt_geom $opt \
        --max_minutes $MAXMIN --out "$d" > "$d/logs/${o}__${video}__${geom}_${opt}.log" 2>&1 &
      i=$((i+th))
    done
  done
done
mkdir -p "$OUT/fem_flow/logs"
for o in $OBJS; do
  for cfg in $FEM_CFGS; do
    IFS=: read -r geom opt <<< "$cfg"
    nohup taskset -c $i python run_fem_pipeline.py --sim fem --flow dis \
      --inp "$INP/$o" --init_ply "$INIT/monophysics__$o/init_aligned_world.ply" --video dataset --geom $geom --opt_geom $opt \
      --max_minutes $FEM_MAXMIN --out "$OUT/fem_flow" > "$OUT/fem_flow/logs/${o}__dataset__${geom}_${opt}.log" 2>&1 &
    i=$((i+1))
  done
done
echo "$(date '+%F %T') 启动完毕，用到第 $((i-1)) 号核" > "$OUT/started.txt"
wait
echo "$(date '+%F %T') ALL_DONE" > "$OUT/all_done.flag"
