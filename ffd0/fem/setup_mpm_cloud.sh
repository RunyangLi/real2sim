#!/usr/bin/env bash
# 云电脑上跑 MPM 版 / 光流版之前的准备：
#   1) conda 环境 fem 里装 taichi 和 opencv
#   2) 把 0 号相机的 RGB 帧拷进 fem_inputs/<材料>__<物体>/images/（算光流要用）
set -u
source ~/miniforge3/etc/profile.d/conda.sh
conda activate fem
# 这台云电脑的 pip 默认走阿里云内网镜像，挂着代理反而连不上，所以先去掉代理装；不行再走 PyPI。
python -c "import taichi, cv2" 2>/dev/null || env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy pip install -q taichi opencv-python-headless 2>&1 | tail -3
python -c "import taichi, cv2" 2>/dev/null || pip install -q -i https://pypi.org/simple taichi opencv-python-headless 2>&1 | tail -3
python -c "import taichi, cv2, jax; print('taichi', taichi.__version__, 'cv2', cv2.__version__, 'jax', jax.__version__)" 2>&1 | grep -v "^\[Taichi\]"
DATA=${DATA:-"$HOME/vx/data/MonoPhysics Dataset"}
INP=${INP:-$HOME/vx/out/fem_inputs}
for d in "$INP"/neohookean__*; do
  name=${d##*/}; obj=${name#*__}; mat=${name%%__*}
  src="$DATA/$mat/$obj/images"
  [ -d "$src" ] || { echo "缺 $src"; continue; }
  mkdir -p "$d/images"; cp "$src"/000_*.png "$d/images/"
  echo "$mat/$obj: $(ls "$d/images" | wc -l) 帧"
done
echo "init: $(ls "${INIT:-$HOME/vx/out/ffd_sam3d}" | wc -l) 个物体"
echo "nproc $(nproc)"; free -g | sed -n 2p
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null
