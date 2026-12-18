#!/usr/bin/env bash
# SAM 3D Objects: install only what inference imports (the full requirements.txt no longer resolves).
# Pins are taken from the official requirements files. The conda env already exists.
set -x
export HTTPS_PROXY=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890
export NO_PROXY=mirrors.cloud.aliyuncs.com,pytorch.org,amazonaws.com,localhost,127.0.0.1
export no_proxy=$NO_PROXY
export PIP_TRUSTED_HOST=mirrors.cloud.aliyuncs.com
cd ~/vx/sam-3d-objects || exit 1
source ~/miniforge3/etc/profile.d/conda.sh
conda activate sam3d-objects || exit 3
set -x
export CUDA_HOME=$CONDA_PREFIX FORCE_CUDA=1
export PIP_EXTRA_INDEX_URL="https://download.pytorch.org/whl/cu121"
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 numpy==1.26.4 || exit 11
cat > /tmp/sam3d_req_min.txt <<'REQ'
numpy==1.26.4
astor==0.8.1
easydict==1.13
hydra-core==1.3.2
igraph==0.11.8
lightning==2.3.3
loguru==0.7.2
open3d==0.18.0
opencv-python==4.9.0.80
optree==0.14.1
pymeshfix==0.17.0
spconv-cu121==2.3.8
timm==0.9.16
xatlas==0.0.9
roma==1.5.1
scikit-image==0.23.1
fvcore==0.1.5.post20221221
einops-exts==0.0.4
ftfy==6.2.0
rootutils==1.0.7
xformers==0.0.28.post3
seaborn==0.13.2
gradio==5.49.0
trimesh
plotly
pyvista
imageio
safetensors
huggingface_hub
plyfile
iopath
MoGe @ git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b
REQ
pip install -r /tmp/sam3d_req_min.txt || exit 12
pip install "pytorch3d @ git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47" || exit 13
export PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html"
pip install kaolin==0.17.0 || exit 14
pip install "gsplat @ git+https://github.com/nerfstudio-project/gsplat.git@2323de5905d5e90e035f792fe65bad0fedd413e7" || exit 15
./patching/hydra || exit 7
pip install --no-deps -e . || exit 16
pip install numpy==1.26.4 || exit 17
python -c "import torch, pytorch3d, kaolin, gsplat, spconv; print('ENV_OK', torch.__version__, torch.cuda.is_available())"
python -c "import sys; sys.path.append('notebook'); from inference import Inference; print('IMPORT_OK')" 2>&1 | tail -5
echo BUILD_DONE
