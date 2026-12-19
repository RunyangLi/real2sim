#!/usr/bin/env bash
# 在官方代码上跑几种几何表示（“臂”），其余全部一样：
#   orig    官方原样：每个粒子的位置自由优化 + 粒子搬运（MCMC）        ← 官方那份代码，未改
#   freeze  官方的 --freeze_geometry：粒子位置冻结，只留整体缩放        ← 官方那份代码，未改
#   ffd     网格 + FFD：粒子嵌在四面体网格里，只优化格点偏移 + 整体缩放  ← 打了补丁的副本，--mesh_ffd
#   ffd0    同 ffd，但格点学习率为 0（应当和 freeze 一样，用来检验补丁）
#
#   OBJS="CHICKEN_NESTING" CAMS="0" ARMS="orig" bash run_arms.sh
#   CAMS="0" ARMS="orig freeze ffd" JOBS=3 bash run_arms.sh
#
# 一个（物体, 相机）的几个臂共用同一个输出目录 -m，所以用的是同一批初始粒子（官方的 particle_cache）；
# 它们在同一个 worker 里依次跑，不同（物体, 相机）之间才并行。已有 performance.json 的会跳过。
set -o pipefail
ROOT=${ROOT:-$HOME/vx/mono}
ENVN=${ENVN:-mono}
# 数据集目录名里有空格（"MonoPhysics Dataset"），给它一个没有空格的链接再用
[ -e "$ROOT/data" ] || [ -L "$ROOT/data" ] || ln -s "$HOME/vx/data/MonoPhysics Dataset/neohookean" "$ROOT/data"
DATA=${DATA:-$ROOT/data}
INIT=${INIT:-$HOME/vx/out/sam3d_init/monophysics/neohookean}
OUT=${OUT:-$ROOT/out}
CFG=${CFG:-config/jukebox/neohookean.json}
OBJS=${OBJS:-$(ls "$DATA/")}
CAMS=${CAMS:-0}
ARMS=${ARMS:-orig freeze ffd}
JOBS=${JOBS:-1}
PROXY=${PROXY:-http://127.0.0.1:7890}
EXTRA=${EXTRA:-}            # 额外参数，原样传给 inv_problem.py（只用于检验时缩短迭代）
export ROOT ENVN DATA INIT OUT CFG ARMS PROXY EXTRA
export PATH=$ROOT/bin:$PATH   # ffmpeg（见 setup_cloud.sh 的 ffmpeg 阶段）
[ -n "${MEMFRAC:-}" ] && export TI_DEVICE_MEMORY_FRACTION=$MEMFRAC   # 并行时每个进程占的显存比例（官方代码写的是 0.6）
mkdir -p "$OUT/logs"

run_pair() {   # $1 = 物体, $2 = 相机
  local obj=$1 cam=$2 cc; cc=$(printf "%02d" "$cam")
  source "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate "$ENVN"
  local init="$INIT/$obj/cam$cc/gaussians_cam.ply" mdir="$OUT/$obj/cam$cc"
  [ -f "$init" ] || { echo "NO_INIT $obj cam$cc"; return; }
  for arm in $ARMS; do
    local code=$ROOT/MonoPhysics flags=""
    case $arm in
      orig|orig_r*) ;;                                # orig_r2：同一条命令再跑一遍，看两次运行之间本来差多少
      freeze*) flags="--freeze_geometry" ;;   # freeze2、freeze3：再跑一遍 freeze，看两次运行之间本来差多少
      ffd0*)  code=$ROOT/MonoPhysics_ffd; flags="--mesh_ffd --ffd_lr 0" ;;
      ffd|ffd_r*) code=$ROOT/MonoPhysics_ffd; flags="--mesh_ffd" ;;
      *) echo "unknown arm $arm"; continue ;;
    esac
    local edir="$mdir/run_$arm" log="$OUT/logs/${obj}_cam${cc}_${arm}.log"
    if [ -f "$edir/performance.json" ]; then echo "SKIP $obj cam$cc $arm"; continue; fi
    echo "START $obj cam$cc $arm $(date '+%F %T')"
    local t0; t0=$(date +%s)
    ( cd "$code" && env HTTP_PROXY=$PROXY HTTPS_PROXY=$PROXY \
        python inv_problem.py -c "$CFG" -s "$DATA/$obj" -m "$mdir" --init_ply "$init" --cam_idx "$cam" --postfix "$arm" $flags $EXTRA ) > "$log" 2>&1
    local rc=$? t1; t1=$(date +%s)
    mkdir -p "$edir"; echo "{\"arm\": \"$arm\", \"exit\": $rc, \"seconds\": $((t1 - t0)), \"code\": \"$(git -C "$code" rev-parse --short HEAD)\", \"flags\": \"$flags $EXTRA\"}" > "$edir/run_info.json"
    echo "END $obj cam$cc $arm exit=$rc $(( (t1 - t0) / 60 ))min"
  done
}
export -f run_pair

for obj in $OBJS; do for cam in $CAMS; do echo "$obj $cam"; done; done \
  | xargs -P "$JOBS" -L 1 bash -c 'run_pair "$0" "$1"'
echo "ALL_DONE $(date '+%F %T')"
