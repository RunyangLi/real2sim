# REPORT：Newton 超弹性软体交互数据集

## 阶段 0：开始前检查（2026-12-16 16:27:18）—— 通过（余量很小）

- 数据目录：~/newton_softbody_ds（/home 分区，/dev/nvme1n1p1）
- /home：总 984 GB，已用 433 GB，剩余 501 GB。门槛 500 GB，刚好通过。
  这块盘还有其他用户在写，剩余空间随时可能跌破 500 GB；阶段 3 会实测单段大小、重新估算，阶段 5 前再查一次。
- 根分区 / 剩余 108 GB，不放数据。
- 更正：本节第一版把 df 的"已用"和"剩余"两列看反了，误判为不通过，已改正（progress.log 第一行是那次误判）。

### 环境（只读检查）
- GPU：NVIDIA RTX 5880 Ada（48 GB，驱动 570.172.18），检查时其它进程已占用约 8.8 GB
- CPU 64 核，内存 125 GB
- conda 环境 newton：newton 1.8.0、warp 1.17.0、trimesh 5.2.2、meshio 5.3.5、imageio 2.38.2、opencv 5.1.0、pyyaml 6.0.4、pyglet 2.1.19
- 缺少：h5py、nvdiffrast、fTetWild（pytetwild / wildmeshing / FloatTetwild_bin）、libigl、PyAV、ffmpeg 命令行

## 假设
- A0：不改动已有的 conda 环境（newton 环境是其他工作在用的）；需要的新包装进本任务自己新建的环境。

## 阶段 1：环境和调研（2026-12-16）—— 通过

环境：新建 conda 环境 `nsd`（从现有 `newton` 环境克隆，没有改动原环境），在 nsd 里另装 h5py、pytetwild（fTetWild 的 Python 绑定）、pyvista、imageio-ffmpeg（自带 ffmpeg 9.0.2 静态版）、PyAV。
pip 的全局镜像源（mirrors.cloud.aliyuncs.com）不可用，安装时临时指定 `--index-url https://pypi.org/simple`，没有改 pip 配置。
Newton 1.8.0、Warp 1.17.0。自带软体例子 `python -m newton.examples softbody_hanging --viewer null --num-frames 120` 跑通（退出码 0，日志 logs/s1_example_hanging.log）。

### a. 四面体弹性的能量形式（读源码 `newton/_src/solvers/vbd/particle_vbd_kernels.py::evaluate_volumetric_neo_hookean_force_and_hessian`）
- 输入的 k_mu、k_lambda 是 Lamé 常数 μ、λ。核内换成 Smith et al. 2018（Stable Neo-Hookean）的参数：μ' = μ，λ' = λ + μ，α = 1 + μ'/λ'。
- 每个单元的能量密度：Ψ(F) = μ'/2 · (tr(FᵀF) − 3) + λ'/2 · (J − α)²，J = det F；没有 Smith 原文里的 −μ/2·log(I_C+1) 项。
  第一 Piola 应力 P = μ'F + λ'(J − α)·cof(F)，F = I 时 P = 0（静止无应力），小应变极限与线弹性的 μ、λ 一致。
- 单元力 = −V₀·P·(∂F/∂x)，V₀ 为静止体积；Hessian 取 μ'I + λ'·vec(cof F)vec(cof F)ᵀ（略去 VBD 逐顶点块里恒为零的项）。
- 阻尼 k_damp [Pa·s]：作用在 Green 应变率上的粘性力 −V₀·k_damp·Σ(Ċ_ij·∂C_ij/∂x)。
- 单轴应力（侧面自由）的解析解，阶段 2 用：λ₁ 为压缩方向伸长比，侧面 P₂₂ = 0 给出 J = α − μ'/(λ'λ₁)，名义应力 P₁₁ = μ'(λ₁ − J/λ₁²)，力 = P₁₁·A₀。

### b. 运动学刚体对软体的接触力
- 能直接读出。SolverVBD 支持观测量 `ObservableKind.CONTACT_F`：每条刚体–软体接触记录（质点、边、面）给出一个力螺旋，是在该步最终迭代结果上用和求解相同的接触力律算出来的，不改变仿真结果。
  每条记录带接触的形状 ID，所以杆上的力和桌面反力可以分开求和（取负号即为作用在软体上的力）。
- 杆的做法：刚体，`integrate_with_external_rigid_solver=True`，每个子步由脚本写入 body_q（本步起止位姿）和 body_qd，VBD 不积分它，即运动学刚体。
- 但读出的力是否等于真实的动量变化，取决于 VBD 是否收敛。32 个立方体（E 从 2 kPa 到 500 kPa，log 均匀）的探针：
  残差 |dP/dt − (F杆 + F桌 + Mg)| / (|F杆| + Mg)，最后 10 帧平均：
  - 每子步 10 次迭代：2 kPa 0.18，35 kPa 0.70，293 kPa 0.84
  - 40 次：2 kPa 0.003，35 kPa 0.12，293 kPa 0.15
  - 100 次：2 kPa 0.000，35 kPa 0.024，293 kPa 0.042
  软材质很快收敛，硬材质要很多次迭代。阶段 2 用这项（力平衡 < 2%）来定子步数和迭代次数；读出方式本身没问题，所以不需要用动量平衡反算。
- 探针里立方体初始就压进桌面 1 mm（质点接触半径），开始几帧有弹跳；正式生成时物体初始放在接触半径之上。

### c. 一个场景里并行 32 个互不接触的物体
- 每个物体放在单独的 world 里：ModelBuilder.add_world(子 builder)，32 次。碰撞管线只生成同一 world 内的接触，不同 world 的物体即使空间重叠也不会互相接触，所以 32 个物体可以放在同一位置、共享同一条杆轨迹的坐标。
- 每个 world 自带一块桌面平面（不用全局地面），这样桌面摩擦系数可以逐段不同；杆也是每个 world 一根（同一条轨迹）。
- 材质逐段不同：add_soft_mesh 的 k_mu、k_lambda、k_damp、密度按 world 分别给。
- 摩擦的混合规则（源码 `_average_contact_material`）：刚度、阻尼取算术平均，摩擦系数取几何平均 √(μ_particle·μ_shape)。所以把软体一侧的 soft_contact_mu 设为 1，形状一侧设为 μ²，实际摩擦系数就是采样值 μ。
- 实测：32 个 2943 顶点的立方体（共 94,176 顶点、437,952 个四面体），每子步 10 次迭代约 15 ms（含逐步把接触力拷回主机，正式脚本会去掉这部分开销）。

### d. 渲染方案
- 选 Newton 自带的 `newton.sensors.SensorCamera`：Warp 写的 GPU 批量相机，一次调用渲染所有 (world, 相机) 视图。它是光线求交，不是三角形光栅化，但符合"优先用 Newton/Warp 自带的批量相机渲染"，不用再引入 nvdiffrast 或 EGL。
- 一次输出 RGB、深度（射线距离或沿光轴的深度）、法向、shape_index（每像素命中的形状编号）。可变形表面（四面体网格的表面三角形）随状态自动同步，在 shape_index 里是固定的哨兵值 0xFFFFFFFD，每个 world 只有一个软体，所以：物体掩码 = 哨兵值，遮挡掩码 = 杆和机械臂的形状编号，都由渲染器直接给出，互不重叠。
- 实测：32 个 world × 8 台相机 = 256 个 512×512 视图，渲染一帧 25 ms（约 10,000 张/秒）；把三种图拷回主机 0.50 s（约 490 张/秒，这部分可以优化）。编码和存盘的速度在阶段 3 实测，目标 ≥ 200 张/秒。
- 可变形表面支持 UV 贴图（随机纹理）、默认光源和环境光可调（随机光照）。
