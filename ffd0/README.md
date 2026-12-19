# ffd0：用 FFD 校正单目重建的几何

这个文件夹做一件事：拿 SAM 3D 从一张图重建出来的物体几何（有误差），用

```
x_world = R_ref · ( s · (x + W(x)·ΔC) ) + t_ref
```

把它校正到和多视角掩码轮廓一致。`s` 是沿参考相机射线的整体尺度，`W` 是 n×n×n Bernstein 格点（FFD）的权重，`ΔC` 是控制点偏移。默认 4×4×4 格点，一共 192 个自由度加 1 个尺度。

物体来自两个数据集：MonoPhysics 数据集（9 个物体，有真值几何）和 Vid2Sim 测试集（12 个物体，没有真值几何）。

这一页讲的是静态版（只看第 0 帧的轮廓，不含物理）。动力学版——把几何和物理参数放在一起、穿过可微 FEM 仿真求敏度——在 [`fem/`](fem/README.md)。同一页里还有后来加的 MPM 版（几何仍是网格 + 节点 + FFD）和光流损失。

## 结论

**MonoPhysics，9 个物体，中位数**（SAM 3D 用相机 0、第 0 帧的一张图重建；留出 2 个相机只做评测）：

| 阶段 | 形状误差 % | 绝对误差 % | 留出视角轮廓 IoU |
|---|---|---|---|
| SAM 3D 初始（经 MonoPhysics 位姿对齐） | 2.93 | 18.4 | 0.17 |
| FFD，1 个视角，只许切向移动（MonoPhysics 的做法） | 3.00 | 18.5 | 0.17 |
| FFD，1 个视角 | 3.06 | 18.5 | 0.17 |
| FFD，3 个视角 | 2.48 | 2.48 | 0.84 |
| FFD，5 个视角 | 1.92 | 1.94 | 0.86 |
| FFD，全部拟合视角（10 个；MINI_EXCAVATOR 是 8 个） | 1.95 | 1.97 | 0.87 |
| FFD 直接拟合真值表面（这个格点能做到的最好结果） | 1.40 | 1.40 | 0.85 |

- 形状误差：先把整体尺度对齐，再算表面 Chamfer 距离，单位是真值包围盒对角线的百分比。
- 绝对误差：不对齐尺度，直接算。

几点：

1. **一个视角不够。** 只用参考视角的轮廓，9 个物体里有 4 个（自由 FFD）或 5 个（只许切向）形状误差反而变大，尺度也改不了。
2. **3 个视角起就有效。** 9 个物体的形状误差全部下降；全部视角时中位数从 2.93% 降到 1.95%。
3. **SAM 3D 最大的问题是尺度。** 初始尺度的中位数偏差是 18.6%，最大 51.8%。用全部视角做 FFD 之后最大只剩 0.55%。
4. **4×4×4 格点有上限。** 直接拿真值表面去拟合，也只能到 1.40%。轮廓拟合（全部视角）走完了这段差距的大约三分之二（各物体的中位数 0.67）。
5. **初始位姿影响不大。** 直接用 SAM 3D 的原始位姿（不做 MonoPhysics 的光度对齐），初始形状误差是 5.19%，多视角 FFD 之后是 1.87%，和对齐过的差不多。

**Vid2Sim，12 个物体**（没有真值几何，只能看留出视角的轮廓 IoU）：中位数从 0.00 升到 0.84（3 个视角）、0.87（5 个视角）、0.87（全部视角）。拟合出来的尺度因子中位数是 0.65，也就是 SAM 3D 给的物体偏大、偏远。

![真实 SAM 3D 误差上的 FFD 校正](results/sam3d/ffd_fig4_sam3d_real.png)

图 4。a：9 个 MonoPhysics 物体的形状误差，细线是单个物体，粗线是中位数。b：绝对误差（对数轴）。c：两种初始位姿的中位数。d：留出视角的轮廓 IoU，两个数据集。“全部视角”是 10 个拟合相机（MINI_EXCAVATOR 有 2 个相机的掩码是坏的，所以是 8 个）。

![三个物体的例子](results/sam3d/ffd_fig5_sam3d_examples.png)

图 5。三个物体的侧视图（参考相机从左往右看）。按初始形状误差选的：最差、中位、最好。灰色是真值表面，彩色是重建的表面点，颜色是到真值表面的距离。

**人为误差的对照实验**（`results/synthetic/`）：在真值几何上人为加误差（整体尺度 + 沿视线拉伸 + 平滑变形），3 个物体、6 个场景、每个 3 个随机种子，一共 18 次。形状误差中位数：初始 2.63% → 1 个视角 2.08% → 2 个视角 1.90% → 3 个视角 1.38% → 5 个视角 1.14%；直接用真值对应点拟合是 0.34%。1 个视角时 18 次里有 3 次变差（只许切向时 5 次）。

## 文件夹里有什么

```
ffd0/
├── ffd_geometry_correction.py   FFD 校正的实现 + 人为误差实验的命令行
├── run_sam3d_batch.py           对每个物体的第一帧跑 SAM 3D（调用 MonoPhysics 官方的 make_init_ply）
├── run_ffd_on_sam3d.py          对 SAM 3D 的结果做 FFD 校正并评测
├── apply_ffd_params.py          把存下来的 FFD 参数施加到任意点上
├── make_sam3d_figures.py        重画图 4、图 5
├── LOCAL_PACKAGE.md             本地数据包（含原始数据集和完整 SAM 3D 输出）的说明
├── scripts/                     云电脑上装环境、下权重用的脚本
├── fem/                         动力学版：FEM + 网格的几何-物理联合辨识（代码和说明，见 fem/README.md）
└── results/
    ├── fem/                     动力学版的结果：汇总表、图 6~8、每次运行的参数和日志
    ├── synthetic/               人为误差实验：两个 CSV + 图 1~3
    └── sam3d/
        ├── ffd_sam3d_metrics_all.csv           每个物体、每种条件一行（270 行）
        ├── ffd_sam3d_summary_by_condition.csv  按条件汇总（中位数、均值、最小、最大）
        ├── ffd_fig4_sam3d_real.png, ffd_fig5_sam3d_examples.png
        ├── objects/<数据集__物体>/              每个物体的点云和 FFD 参数（见下）
        ├── init_preview/                       SAM 3D 的渲染对比图 + 相机内参
        └── logs/                               运行日志
```

## 怎么用这些结果

**看指标。** `ffd_sam3d_metrics_all.csv` 的主要列：

| 列 | 含义 |
|---|---|
| `init` | `sam3d` = 经 MonoPhysics 位姿对齐的 SAM 3D；`sam3d_raw` = SAM 3D 原始位姿 |
| `stage` | `init` 初始；`tan1` 1 视角只许切向；`v1` `v3` `v5` 1、3、5 个视角；`vall` 全部拟合视角；`gt3d` 直接拟合真值表面 |
| `cd_shape` / `cd_raw` | 形状误差 / 绝对误差（% 真值包围盒对角线）；Vid2Sim 没有真值，这两列是空的 |
| `s_align` | 要把结果乘上多少倍尺度才最贴合真值（1 = 尺度正确） |
| `s_total` | 拟合出来的整体尺度因子 |
| `iou_hold_mask` | 留出相机里，投影点和数据集掩码的 IoU |
| `iou_ref_mask` | 参考相机里的 IoU |

**拿几何。** `objects/<物体>/` 里都是世界坐标下的点云（PLY，2 万个点；同一种初始位姿下，各个文件的点一一对应）：

| 文件 | 内容 |
|---|---|
| `init_aligned_world.ply`、`init_raw_world.ply` | SAM 3D 的初始几何（两种位姿） |
| `ffd_<aligned\|raw>_<N>views_world.ply` | 用 N 个视角的轮廓校正后的几何 |
| `ffd_<aligned\|raw>_1view_tangential_world.ply` | 1 个视角、只许切向移动 |
| `ffd_<aligned\|raw>_gt3d_world.ply` | 直接拟合真值表面（只有 MonoPhysics） |
| `ffd_params_<aligned\|raw>.json` | FFD 参数：每种条件一套 `s_coarse, s_fit, D(n³×3), lo, hi, n`，外加 `_meta`（参考相机位姿、拟合相机、留出相机） |

**把 FFD 参数用到自己的点上**（比如网格顶点、物理粒子）：

```bash
# 核对：用参数重算一遍，和存的点云比（偏差在 1e-7 量级）
python apply_ffd_params.py --object_dir results/sam3d/objects/monophysics__neohookean__PEEKABOO_ROLLER \
    --init aligned --key silhouette_3views --check
# 对自己的点施加同一个变形
python apply_ffd_params.py --object_dir results/sam3d/objects/vid2sim__bell --init aligned \
    --key silhouette_10views --points my_points_world.ply --out my_points_corrected.ply
```

`gt3d` 那一套参数可以当作“这个初始几何对应的真值 FFD 参数”：它是把 SAM 3D 的初始几何变到真值表面所需要的 ΔC 和尺度。

**真值几何在哪。** MonoPhysics 的真值就是数据集里的 `particles/000.ply`（约 10 万个 MPM 粒子；注意 `points3d.ply` 不是真值）。Vid2Sim 测试集不带真值几何，只有图像、掩码和相机。评测时导出的真值表面点 `gt_surface_world.ply` 来自数据集，没有放进这个公开仓库，本地数据包里有；重跑评测也会写出来。

## 怎么重跑

**0. 数据。** 原始数据集不在仓库里，下载地址：

- MonoPhysics 数据集：<https://drive.google.com/drive/folders/1CWgiC5zZxk5lKad5dW7rlVZyyosm9rOg>（解压后是 `MonoPhysics Dataset/{neohookean,plasticine}/<物体>/`）
- Vid2Sim 测试集 `GSO.zip`：<https://drive.google.com/file/d/1VOCkvOLDFmJW0Ma6tqwaXW6vSRxhxe49>（解压后是 `GSO/<物体>/`）

**1. 人为误差实验**（只要 numpy、scipy、pillow，不要 GPU）：

```bash
python ffd_geometry_correction.py --scene_dir ".../MonoPhysics Dataset/neohookean/PEEKABOO_ROLLER" \
    --frame 17 --error_seed 7200
```

**2. 跑 SAM 3D**（要 ≥32 GB 显存的 GPU）。环境和权重见 `scripts/README.md`。权重在 Hugging Face 上要先申请（`facebook/sam-3d-objects`），不能再分发，所以不在仓库里。

```bash
# 在 sam3d-objects 环境里，从 sam-3d-objects 仓库根目录运行
python run_sam3d_batch.py --sam3d_repo ~/vx/sam-3d-objects --monophysics_code ~/vx/MonoPhysics \
    --mono_root "$HOME/vx/data/MonoPhysics Dataset" --vid_root ~/vx/data/GSO --out ~/vx/out/sam3d_init
```

每个物体 13~28 秒（RTX 5880 Ada）。

**3. FFD 校正 + 评测**（CPU，numpy）：

```bash
for i in 0 1 2 3; do
  python run_ffd_on_sam3d.py --init_root ~/vx/out/sam3d_init --mono_root "$HOME/vx/data/MonoPhysics Dataset" \
      --vid_root ~/vx/data/GSO --out ~/vx/out/ffd_sam3d --shard $i/4 &
done; wait
# 单视角、只许切向的那一组是后来单独补的
for i in 0 1 2 3; do
  python run_ffd_on_sam3d.py --init_root ~/vx/out/sam3d_init --mono_root "$HOME/vx/data/MonoPhysics Dataset" \
      --vid_root ~/vx/data/GSO --out ~/vx/out/ffd_sam3d --conds mono_tan --shard $i/4 &
done; wait
python -c "import glob, pandas as pd; pd.concat(map(pd.read_csv, sorted(glob.glob('$HOME/vx/out/ffd_sam3d/metrics_*shard*.csv')))).to_csv('$HOME/vx/out/ffd_sam3d/metrics_all.csv', index=False)"
```

单次拟合的时间（中位数）：1 个视角 1.8 秒，3 个 4.5 秒，5 个 6.8 秒，全部 12.7 秒；拟合真值表面 47 秒。

**4. 画图：**

```bash
python make_sam3d_figures.py                                  # 图 4
python make_sam3d_figures.py --gt_root ~/vx/out/ffd_sam3d     # 图 4 + 图 5（图 5 要真值表面）
```

## 方法细节

- 格点坐标轴和参考相机对齐（z = 视线方向）。优化顺序：先只调尺度，再 2×2×2，再 n×n×n（Bernstein 升阶，位移场不变）。
- 轮廓损失两项：包含（投影点不能落到掩码外面，用掩码的距离变换；画面外一圈 96 像素算“未知”，不罚）和覆盖（掩码里的采样点附近 2.5 像素内要有投影点）。
- 正则：相邻控制点偏移之差（0.0005）和偏移大小（0.0001）。numpy 手写 Adam，余弦学习率。
- 多视角时先在 0.25×~4× 之间粗搜尺度，再精调。
- 拟合相机从参考相机开始，之后每次加入视线方向离已选相机最远的那个；留出的 2 个相机随机选，不参与拟合。
- 指标里的“表面点”用邻域质心偏移来判定，所以重建内部的点不计入 Chamfer。

## 要注意的地方

- **掩码是数据集给的，不是分割出来的。** 真实视频里掩码会有误差，结果会差一些。
- **多视角需要多个相机。** 单目视频只有 1 个视角，这里的结果说明单靠轮廓修不了深度方向的误差和尺度。
- 每个物体只做了相机 0、第 0 帧这一种设置，没有换参考相机或换帧重复。
- `plasticine/OWL_SORTER` 没有结果：数据集里它的 288 张图和 288 张掩码全是 0 字节（Google Drive 上的原文件就是这样）。`plasticine/MINI_EXCAVATOR` 有 60 张掩码是 0 字节，坏的相机被跳过，所以它只有 10 个相机可用。
- SAM 3D 的环境不是按官方 `requirements.txt` 全量装的（2026-12 已经解不出来），只装了推理用到的包，版本号沿用官方的固定值。
- 仓库里的点云是 2 万点的抽样。完整的 SAM 3D 高斯（不透明度大于 0.5 的每个物体有 28~74 万个，全部文件共 1.4 GB）在本地数据包里。

## 来源

- MonoPhysics 代码：<https://github.com/daniel03c1/MonoPhysics>（`make_init_ply.py` 负责跑 SAM 3D 并对齐到相机）
- SAM 3D Objects：<https://github.com/facebookresearch/sam-3d-objects>
- Vid2Sim：测试集 `GSO.zip`，12 个物体，每个 12 个相机
