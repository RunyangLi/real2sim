# 云电脑上的环境与数据脚本

这些脚本是在云电脑（`~/vx/`）上实际运行过的版本，路径按 `~/vx/...` 写死。

| 脚本 | 作用 |
|---|---|
| `build_sam3d_env.sh` | 安装 SAM 3D Objects 推理所需的依赖（conda 环境 `sam3d-objects` 需先用官方 `environments/default.yml` 建好） |
| `wait_and_download.sh` | 等 Hugging Face 对 `facebook/sam-3d-objects` 的访问申请通过后，自动下载权重到 `checkpoints/hf` |
| `status.sh` | 打印安装、权重、数据下载的进度 |
| `make_local_package.sh` | 把代码、结果、原始数据集打成一个包 `real2sim_ffd0_package.zip`（内容见 `../LOCAL_PACKAGE.md`） |

说明：

- 官方 `requirements.txt` 的完整依赖在 2026-12 已经无法被 pip 解出（NGC 的 pip 源连不上，解析器回退到要源码编译的旧版 matplotlib）。这里只装推理代码实际 import 的包，版本号沿用官方 requirements 里的固定值。默认注意力后端是 `sdpa`，所以没有装 `flash_attn`。
- 网络：Hugging Face、Google Drive、raw.githubusercontent.com 走本机代理 `127.0.0.1:7890`；PyPI 走阿里云内网镜像；PyTorch、kaolin 的包直连。
- 权重（13.2 GB）受限许可，不能再分发，所以不在仓库里。
