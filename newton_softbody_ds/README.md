# newton_softbody_ds

云电脑 `~/newton_softbody_ds/code/` 的代码镜像（Newton 1.8 / Warp 1.17，conda 环境 `nsd`）。代码里的根目录由环境变量 `NSD_ROOT` 决定，默认 `~/newton_softbody_ds`。

| 文件 | 作用 |
|---|---|
| `gen_shapes.py` | 形状 A/B/C 的表面与 fTetWild 四面体网格 |
| `make_plan.py`、`plan.py` | 材质采样（E 对数均匀 2–500 kPa、ν、ρ、阻尼、摩擦）、交互与划分（train/test1–4），写 `plan.json` |
| `sim_core.py`、`sim_group.py` | SolverVBD 多世界组仿真、按材质的接触刚度、检查（NaN、单元翻转、穿透、杆端进入物体、飞出）、写 `sim.h5` |
| `ur_kin.py`、`interact.py` | UR5e 运动学（DH）与戳压/掉落轨迹 |
| `run_sim.py` | 可续跑的批量仿真驱动（锁、done 标记、failed.csv、失败率 >25% 自动 STOP、磁盘/显存检查） |
| `render.py`、`render_group.py`、`check_render.py` | 8 相机 GPU 渲染（RGB H.264、16 位深度、物体/遮挡掩码）与掩码检查 |
| `showcase.py` | 展示视频（总览相机 + 4 个数据视角 + 参数叠字） |
| `s1_probe.py`、`s2_*.py`、`sim_core_fs.py` | 阶段 1/2 的验证（单轴解析解、收敛、力平衡） |
| `t_*.py`、`demo_render*.sh` | 诊断与演示脚本（接触刚度、穿透、掉落单元翻转、演示渲染） |
| `clip.py`、`pull.sh`、`common.py` | 剪贴板传输与公共工具（PID 记录、进度、GPU 空闲量） |
