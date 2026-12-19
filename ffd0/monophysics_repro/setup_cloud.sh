#!/usr/bin/env bash
# 在云电脑上搭 MonoPhysics 官方代码的环境（照官方 README），取官方代码的固定提交，
# 另外放一份打了 mesh_ffd 补丁的副本。官方那份保持原样，不改一个字。
#
#   bash setup_cloud.sh              # 全部阶段；做完的会跳过
#   bash setup_cloud.sh torch check  # 只做指定阶段
#
# 阶段：env cuda torch repos p3d gsplat deps subs patch check
# 结果：$ROOT/MonoPhysics（官方原样）、$ROOT/MonoPhysics_ffd（官方 + 补丁）、conda 环境 $ENVN
set -o pipefail   # 不加 -u：conda activate 的脚本里有未定义变量
ROOT=${ROOT:-$HOME/vx/mono}
ENVN=${ENVN:-mono}
COMMIT=${COMMIT:-ea780e0}
PROXY=${PROXY:-http://127.0.0.1:7890}
HERE=$(cd "$(dirname "$0")" && pwd)
CODE=$ROOT/MonoPhysics
FFD=$ROOT/MonoPhysics_ffd
SRC=$ROOT/src
mkdir -p "$ROOT" "$SRC"
source "$HOME/miniforge3/etc/profile.d/conda.sh"

px()   { env HTTP_PROXY=$PROXY HTTPS_PROXY=$PROXY http_proxy=$PROXY https_proxy=$PROXY "$@"; }
nopx() { env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy -u ALL_PROXY -u all_proxy "$@"; }
# pip：先用机器自带的镜像（不走代理），不行再走代理上 PyPI
pipi() { nopx pip install "$@" || px pip install -i https://pypi.org/simple "$@"; }
# git clone 走代理，断线就重试；目标目录是最后一个参数
gclone() { local n dst="${@: -1}"; for n in 1 2 3 4; do px git clone "$@" && return 0; echo "clone failed (try $n)"; rm -rf "$dst"; sleep 5; done; return 1; }
say()  { echo; echo "=== [$1] $(date '+%F %T')"; }
fail() { echo "STAGE_FAILED $1"; exit 1; }

STAGES=${*:-env cuda torch repos p3d gsplat deps subs patch check}
for st in $STAGES; do
  say "$st"
  case $st in
    env)
      if conda env list | grep -qE "^$ENVN\s"; then echo "env $ENVN exists"; else
        nopx conda create -y -n "$ENVN" python=3.10 || px conda create -y -n "$ENVN" python=3.10 || fail env
      fi ;;
    cuda)   # 官方 README：conda install nvidia::cuda-toolkit==12.8.0（编译 gsplat / pytorch3d / 两个子模块要用 nvcc）
      conda activate "$ENVN"
      if [ -x "$CONDA_PREFIX/bin/nvcc" ]; then nvcc --version | tail -2; else
        px conda install -y -n "$ENVN" "nvidia::cuda-toolkit==12.8.0" || nopx conda install -y -n "$ENVN" "nvidia::cuda-toolkit==12.8.0" || fail cuda
      fi ;;
    torch)
      conda activate "$ENVN"
      if python -c "import torch,torchvision,sys; sys.exit(0 if torch.__version__.startswith('2.7.1') else 1)" 2>/dev/null; then echo "torch ok"; else
        px pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128 \
          || nopx pip install "torch==2.7.1+cu128" "torchvision==0.22.1+cu128" -f https://mirrors.aliyun.com/pytorch-wheels/cu128/ || fail torch
      fi
      python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" ;;
    repos)
      [ -d "$CODE/.git" ] || gclone https://github.com/daniel03c1/MonoPhysics.git "$CODE" || fail repos
      git -C "$CODE" checkout -q "$COMMIT" || fail repos
      echo "MonoPhysics at $(git -C "$CODE" rev-parse --short HEAD); modified files: $(git -C "$CODE" status --porcelain --untracked-files=no | wc -l)"
      [ -d "$CODE/SEA-RAFT/.git" ] || gclone https://github.com/princeton-vl/SEA-RAFT.git "$CODE/SEA-RAFT" || fail repos
      echo "SEA-RAFT at $(git -C "$CODE/SEA-RAFT" rev-parse --short HEAD)"
      [ -d "$SRC/pytorch3d/.git" ] || gclone --depth 1 https://github.com/facebookresearch/pytorch3d.git "$SRC/pytorch3d" || fail repos
      echo "pytorch3d at $(git -C "$SRC/pytorch3d" rev-parse --short HEAD)"
      [ -d "$SRC/gsplat/.git" ] || gclone --depth 1 --recursive --shallow-submodules --branch v1.4.0 https://github.com/nerfstudio-project/gsplat.git "$SRC/gsplat" || fail repos
      echo "gsplat at $(git -C "$SRC/gsplat" describe --tags)" ;;
    p3d)
      conda activate "$ENVN"; export CUDA_HOME=$CONDA_PREFIX
      python -c "import pytorch3d" 2>/dev/null && echo "pytorch3d ok" || pipi "$SRC/pytorch3d" --no-build-isolation || fail p3d ;;
    gsplat)
      conda activate "$ENVN"; export CUDA_HOME=$CONDA_PREFIX
      python -c "import gsplat" 2>/dev/null && echo "gsplat ok" || pipi "$SRC/gsplat" --no-build-isolation || fail gsplat ;;
    deps)
      conda activate "$ENVN"
      pipi tqdm matplotlib trimesh opencv-python plyfile einops scipy open3d || fail deps
      pipi lpips geomloss pykeops || fail deps
      pipi taichi==1.4.0 || fail deps
      pipi huggingface_hub safetensors || fail deps ;;
    subs)
      conda activate "$ENVN"; export CUDA_HOME=$CONDA_PREFIX
      # conda 带来的新版 gcc 下，diff_pixel_coords 的头文件缺 <cstdint>（uint32_t 未定义）。
      # 不改官方源码，只在编译时预先包含这个头文件。
      export NVCC_APPEND_FLAGS="-include cstdint" CXXFLAGS="${CXXFLAGS:-} -include cstdint" CFLAGS="${CFLAGS:-} -include cstdint"
      python -c "import knn" 2>/dev/null && echo "knn ok" || pipi "$CODE/submodules/knn" --no-build-isolation || fail subs
      python -c "import diff_pixel_coords" 2>/dev/null && echo "diff_pixel_coords ok" || pipi "$CODE/submodules/diff_pixel_coords" --no-build-isolation || fail subs ;;
    patch)  # 打补丁的副本：官方同一提交的另一份工作区 + mesh_ffd.patch + lib/mesh_ffd.py
      if [ ! -d "$FFD" ]; then git -C "$CODE" worktree add -q --detach "$FFD" "$COMMIT" || fail patch; fi
      if ! grep -q "mesh_ffd" "$FFD/inv_problem.py"; then
        git -C "$FFD" apply --check "$HERE/mesh_ffd.patch" && git -C "$FFD" apply "$HERE/mesh_ffd.patch" || fail patch
      fi
      cp "$HERE/lib/mesh_ffd.py" "$FFD/lib/mesh_ffd.py"; mkdir -p "$FFD/tests"; cp "$HERE"/tests/*.py "$FFD/tests/"
      [ -e "$FFD/SEA-RAFT" ] || ln -s "$CODE/SEA-RAFT" "$FFD/SEA-RAFT"
      echo "official copy, modified files: $(git -C "$CODE" status --porcelain --untracked-files=no | wc -l)   patched copy: $(git -C "$FFD" diff --stat | tail -1)" ;;
    check)
      conda activate "$ENVN"
      nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv
      python - <<'EOF' || fail check
import torch, torchvision, pytorch3d, gsplat, taichi as ti, knn, diff_pixel_coords, lpips, geomloss, open3d, cv2
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| gpu", torch.cuda.get_device_name(0))
print("pytorch3d", pytorch3d.__version__, "| gsplat", gsplat.__version__, "| taichi", ti.__version__, "| open3d", open3d.__version__)
ti.init(arch=ti.cuda)
x = ti.field(ti.f32, shape=8)
@ti.kernel
def fill():
    for i in x: x[i] = i * 2.0
fill(); print("taichi on cuda:", x.to_numpy().tolist())
EOF
      ( cd "$FFD" && python tests/test_mesh_ffd.py | tail -1 && python tests/test_mesh_ffd_torch.py | tail -1 ) || fail check ;;
    *) echo "unknown stage $st"; exit 2 ;;
  esac
done
echo; echo "SETUP_DONE $(date '+%F %T')"
