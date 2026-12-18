# 本地数据包说明（real2sim_ffd0_package）

这个包 = GitHub 仓库 `RunyangLi/real2sim`（分支 `ffd0-geometry`）里的 `ffd0/` 文件夹，加上仓库里没放的东西：原始数据集、完整的 SAM 3D 输出、真值表面点。

## 里面有什么

```
real2sim_ffd0_package/
├── README_package.md            就是这个文件
├── ffd0/                        和 GitHub 上的 ffd0/ 一样：代码、图、表、每个物体的点云和 FFD 参数
├── results_full/
│   ├── ffd_sam3d/               评测的原始输出。比仓库多了 9 个 MonoPhysics 物体的 gt_surface_world.ply（真值表面点）
│   ├── sam3d_init/              SAM 3D 的完整输出（21 个物体，1.4 GB）
│   └── logs/                    装环境、跑 SAM 3D、跑评测的日志
└── datasets/
    ├── GSO.zip                          Vid2Sim 测试集（12 个物体，1.9 GB，原文件）
    ├── MonoPhysics_Dataset_part1.zip    MonoPhysics 数据集（Google Drive 打包成两份，原文件）
    └── MonoPhysics_Dataset_part2.zip
```

## 怎么用

**1. 先看结论。** 打开 `ffd0/README.md`，里面有结果表和图。图在 `ffd0/results/sam3d/` 和 `ffd0/results/synthetic/`。

**2. 看几何。** 用 MeshLab 或 CloudCompare 打开 `ffd0/results/sam3d/objects/<物体>/` 里的 PLY：

- `init_aligned_world.ply`：SAM 3D 的初始几何
- `ffd_aligned_3views_world.ply` 等：校正后的几何
- 真值表面在 `results_full/ffd_sam3d/<物体>/gt_surface_world.ply`（只有 MonoPhysics 的 9 个物体有）

把三个一起拖进去就能看出差别。

**3. 解压数据集。**

```bash
cd datasets
unzip GSO.zip                              # 得到 GSO/<物体>/
unzip MonoPhysics_Dataset_part1.zip        # 两份解压到同一个文件夹
unzip MonoPhysics_Dataset_part2.zip        # 得到 "MonoPhysics Dataset/{neohookean,plasticine}/<物体>/"
```

**4. 在自己电脑上重跑（不要 GPU）。** 只需要 `pip install numpy scipy pillow pandas matplotlib`。在包的根目录运行：

```bash
# 人为误差实验（一个场景，几十秒）
python ffd0/ffd_geometry_correction.py --scene_dir "datasets/MonoPhysics Dataset/neohookean/PEEKABOO_ROLLER" --frame 17 --error_seed 7200

# 用现成的 SAM 3D 输出重跑 FFD 校正和评测（21 个物体；云电脑上拟合本身共 33 分钟，再加读文件和算指标的时间）
python ffd0/run_ffd_on_sam3d.py --init_root results_full/sam3d_init \
    --mono_root "datasets/MonoPhysics Dataset" --vid_root datasets/GSO --out my_ffd_out

# 重画图 4 和图 5
python ffd0/make_sam3d_figures.py --gt_root results_full/ffd_sam3d --out_dir my_figs

# 把某一套 FFD 参数用到自己的点上（世界坐标 PLY）
python ffd0/apply_ffd_params.py --object_dir ffd0/results/sam3d/objects/vid2sim__bell \
    --init aligned --key silhouette_10views --points my_points_world.ply --out my_points_corrected.ply
```

**5. 重跑 SAM 3D（要 GPU）。** 见 `ffd0/README.md` 的“怎么重跑”和 `ffd0/scripts/README.md`。权重要自己在 Hugging Face 上申请和下载，包里没有。

## SAM 3D 输出的格式

`results_full/sam3d_init/<数据集>/…/<物体>/cam00/`：

| 文件 | 内容 |
|---|---|
| `gaussians_cam.ply` | 3D 高斯（标准 3DGS 的 PLY），在相机 0 的 OpenCV 相机坐标系里（x 右、y 下、z 前）。已经过 MonoPhysics 的位姿对齐 |
| `gaussians_cam_raw.ply` | 同上，SAM 3D 的原始位姿 |
| `compare.png`、`compare_raw.png` | 原图、渲染、叠加（红 = 渲染轮廓，绿 = 掩码） |
| `K.npy` | 相机内参（3×3） |

转到世界坐标：`x_world = R·x_cam + t`，`R`、`t` 取该相机的 c2w。MonoPhysics 的相机在 `camera.json` 里；Vid2Sim 的在 `transforms_train.json` 里（Blender 约定，y、z 轴要取反才是 OpenCV 约定）。`ffd0/run_ffd_on_sam3d.py` 里有现成的读法。

## 数据集本身的问题

- `plasticine/OWL_SORTER`：288 张图和 288 张掩码全是 0 字节，用不了。Google Drive 上的原文件就是这样。
- `plasticine/MINI_EXCAVATOR`：有 60 张掩码是 0 字节。
- Vid2Sim 测试集没有真值几何，只有图像、掩码、相机。
- MonoPhysics 的真值几何是 `particles/<帧>.ply`；`points3d.ply` 不是真值。

## 不在包里的

- SAM 3D 的权重（13.2 GB，受限许可，不能再分发）。
- 云电脑上的 conda 环境 `sam3d-objects`（装法见 `ffd0/scripts/build_sam3d_env.sh`）。
