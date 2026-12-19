# 在官方代码上复现 MonoPhysics，只把粒子换成“网格节点 + FFD”

这个目录和 `../fem/` 不同：`../fem/` 是我自己写的简化版；这里**直接用 MonoPhysics 的官方代码**
（[daniel03c1/MonoPhysics](https://github.com/daniel03c1/MonoPhysics)，提交 `ea780e0`），
损失、MPM、外观优化、评测都原样不动，只改一处：粒子位置怎么参数化。

状态：代码和本地自检已完成；云电脑上的实验还没跑，结果跑完后补在这里。

## 改了什么

官方做法：10 万个粒子，每个粒子的位置都是自由变量（学习率 0.001），每 10 次迭代再做一次粒子搬运/增殖（MCMC）。

这里（`--mesh_ffd`）：

1. 用初始粒子建一个体素四面体网格（体素边长 = 包围盒对角线的 1/16，每个体素切 6 个四面体）。
2. 每个粒子记下它在所在四面体里的重心坐标，以后跟着 4 个节点走：`x_p = Σ_b w_pb · X_节点`。
3. 网格节点跟着一个 FFD 格点走：`X_节点 = X_节点0 + W · ΔC`（Bernstein 权重，2³ 个格点，第 100 次迭代升到 4³，升阶前后位移场不变）。
4. 所以 `x_p = x_p0 + M · ΔC`，`M = B · W` 是常数矩阵。几何上要优化的只有 ΔC（最多 64×3 个数）和官方原有的整体缩放。
5. 官方的损失照常把梯度算到每个粒子上，这里把它拉回格点：`∂L/∂ΔC = Mᵀ · ∂L/∂x`，用 Adam 走一步，再把粒子位置写回 `x_p0 + M · ΔC`。
6. 粒子位置优化器不建，粒子搬运/增殖关掉（和官方的 `--freeze_geometry` 一样）。不透明度、协方差、颜色照常优化。

格点学习率取官方的粒子位置学习率（0.001）：Bernstein 权重非负且和为 1，所以每一步每个粒子在每个坐标上最多移动一个学习率，和官方每个粒子的步长上限相同。

三种几何表示（“臂”）对比，其余全部相同、初始粒子也是同一批：

| 臂 | 几何自由度 | 用哪份代码 |
|---|---|---|
| `orig` | 每个粒子的位置 + 粒子搬运 + 整体缩放 | 官方原样 |
| `freeze` | 只有整体缩放（官方的 `--freeze_geometry`） | 官方原样 |
| `ffd` | FFD 格点偏移 + 整体缩放 | 官方 + 本目录的补丁 |

## 文件

| 文件 | 内容 |
|---|---|
| `mesh_ffd.patch` | 对官方 `ea780e0` 的补丁：`inv_problem.py`、`lib/training_utils.py`、`scene/gaussian_model.py`，共 99 行 |
| `lib/mesh_ffd.py` | 新文件：体素四面体网格、重心坐标嵌入、FFD 权重、升阶 |
| `tests/test_mesh_ffd.py` | 自检（只要 NumPy）：嵌入、`M·ΔC`、梯度对差分、升阶 |
| `tests/test_mesh_ffd_torch.py` | 自检（PyTorch，CPU 即可）：按 `GaussianModel` 里的写法走优化步 |
| `setup_cloud.sh` | 照官方 README 搭环境；官方代码一份原样、一份打补丁 |
| `run_arms.sh` | 跑各个臂 |
| `collect.py` | 把结果汇成表 |
| `LICENSE_MonoPhysics.md` | 官方代码的许可证原文 |

补丁里带有官方代码的少量上下文行，按官方许可证（仅限研究和非商业用途）发布，许可证原文见 `LICENSE_MonoPhysics.md`。官方代码本身不在这个仓库里。

## 用法

```bash
bash setup_cloud.sh                                    # 环境 + 官方代码 + 打补丁的副本 + 自检
OBJS="CHICKEN_NESTING" CAMS="0" ARMS="orig" bash run_arms.sh      # 官方原样跑一个场景
CAMS="0" ARMS="orig freeze ffd" bash run_arms.sh                  # 第一轮
CAMS="2 5 7 10" ARMS="orig ffd" bash run_arms.sh                  # 第二轮
python collect.py --out_root ~/vx/mono/out --dst ~/vx/mono/results
```

单独用补丁：

```bash
git clone https://github.com/daniel03c1/MonoPhysics && cd MonoPhysics && git checkout ea780e0
git apply /path/to/mesh_ffd.patch && cp /path/to/lib/mesh_ffd.py lib/
python inv_problem.py -c config/jukebox/neohookean.json -s <数据集>/<场景> -m <输出目录> \
    --init_ply <...>/gaussians_cam.ply --cam_idx 0 --mesh_ffd
```

`--mesh_ffd` 的选项：`--ffd_nv`（包围盒对角线上的体素数，默认 16）、`--ffd_lattice`（初始格点，默认 2）、
`--ffd_lattice_fine`（升阶后，默认 4）、`--ffd_refine_at`（第几次迭代升阶，默认 100）、
`--ffd_lr`（格点学习率，默认取粒子位置学习率）、`--ffd_lam_s` / `--ffd_lam_m`（格点平滑 / 幅度正则，默认 0）。
这次运行除输出官方的文件外，还多存一个 `mesh_ffd.npz`（网格、嵌入、最终的格点偏移）。

## 自检（本地，CPU）

`python tests/test_mesh_ffd.py`，10 万个合成粒子（535 个节点、1908 个四面体）和数据集里一个物体的 3 万个粒子（623 个节点、2268 个四面体）各跑一遍：

| 检查 | 结果 |
|---|---|
| 重心坐标还原粒子位置（误差 / 包围盒对角线） | 7e-16、3e-16 |
| `M·ΔC` 和“先移节点、再在四面体里插值”的差 / 对角线 | 8e-16、3e-16 |
| 拉回格点的梯度和中心差分的相对差 | 9e-11、3e-11 |
| 2³ 升到 4³ 后位移场的变化 / 对角线 | 6e-17、3e-17 |

`python tests/test_mesh_ffd_torch.py`（float32，和实际运行一样；要在打了补丁的官方代码目录里跑，它直接读 `scene/gaussian_model.py` 里那三个新方法的源码来测）：10 万个合成粒子，

| 检查 | 结果 |
|---|---|
| 建好网格后、零梯度走一步后、学习率为 0 走三步后，粒子位置的变化 | 都是 0（一位不差） |
| 交给格点优化器的梯度和自动求导的相对差 | 0 |
| 一步之内粒子最大位移 / (√3 × 学习率) | 0.78（应 ≤ 1） |
| 升阶前后粒子位置的变化 / 对角线 | 2e-7 |
| 可达目标的拟合：损失 结束 / 开始 | 1.6e-4 |

还没做的检查（要 GPU）：`--mesh_ffd --ffd_lr 0` 和官方 `--freeze_geometry` 的结果逐数对比。
