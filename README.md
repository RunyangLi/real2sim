# real2sim：PokeFlex FoamDice 几何 + 材料联合辨识

本仓库是云电脑 `~/r2s_pokeflex/` 下全部项目代码的镜像，目录结构与云电脑一致（代码里的路径写死为 `~/r2s_pokeflex/...`，所以克隆到 `~/r2s_pokeflex` 就能对上）。

- 项目总状态：`docs/PROJECT_STATE.md`
- 联合辨识框架介绍：`docs/joint_id_framework_prompt.md`
- 最新一轮（vbd0）结果：`docs/vbd0_report.md`、`docs/vbd0_progress.md`、`docs/vbd0_contact_report.md`

## 目录

| 目录 | 内容 |
|---|---|
| `phys/` | 底层：PokeFlex take 的导出与检查（`export_*.py`、`inspect_take.py`）、掉落仿真 `drop_sim.py`（显式 FEM 的 Warp 核和基础件）、戳压仿真 `poke_sim.py`、渲染、`clip.py`（剪贴板传输工具）、`env.sh` |
| `stage0/` | 数据切分（`split.json`）、戳压窗口划分 |
| `stage1/` | 网格（`s1_mesh.py`）、本构变体 `s1_var.py` |
| `stage2/` | 粘弹 Prony 级数变体 `s2_var.py` 与测试 |
| `stage3/` | 塑性/接触变体 `s3_var.py`、掉落几何、回归 |
| `stage4/` | 网格 g5、`s4_var.py`、`s4_runs.py`（R4 调度）、谱/预算 |
| `stage5/` | **显式 FEM 前向** `s5_var.py`（`run_poke_v4`）与 `s5_runs.py`（`mesh("g5")`、take 轨迹读取、批量前向） |
| `mpm0/` | MPM 对照实现 |
| `joint0/` | 联合辨识的盘点和冒烟测试 |
| `agent0/` | 五条规则下的固定流程与 agentic 流程（合成场景 A/B/C、点云观测、LLM orchestrator）；`scenarios/*/public.json` 为公开部分 |
| `vbd0/` | 最新一轮：几何（G：轴缩放 → 14 柄 CBD → 4×4×4 FFD）+ 材料（σ_eq, ε_p, H, s, g1）联合辨识，力–几何 7 步回环（F）与 LLM harness（A） |
| `docs/` | 规则、进度、报告、工作日志（`vbd0_NOTES.md`） |
| `ad0/` | 可微前向（显式 FEM、stable neo-Hookean、float64，Warp tape）：几何/问题定义、真实 take 场景、梯度检查与诊断、报告生成 |
| 根目录脚本 | `setup_r2s.sh`、`r2s_preflight.sh`、`run_object.sh`、`resume_object.sh`、`prep_refs.py`、`st.py`：real2sim-harness 管理会话的安装、预检、运行/续跑与参考输入准备（API key 只从环境变量读，不在仓库里） |
| `newton_softbody_ds/` | **Newton 超弹性软体交互数据集流水线**（云电脑 `~/newton_softbody_ds/code/`，SolverVBD + Neo-Hookean、UR5e 运动学戳压与掉落、8 相机 GPU 渲染）；`REPORT.md` 为阶段报告 |
| `real2worlds2real/` | 云电脑 `~/real2worlds2real`（上游 real2worlds2real 的稀疏检出，只含 `real2sim/`）的固定提交号、本地改动补丁与改动后的 3 个文件、还原步骤；根目录的 harness 脚本依赖它 |

### 前向调用链

```
vbd0/v_common.py  ──(子进程, 内容缓存)──>  vbd0/v_fwd_exp.py
  └─ import stage5/s5_runs.py  ──>  stage4/s4_runs.py (R4，网格与调度)
       └─ stage5/s5_var.py  run_poke_v4（显式 FEM）
            └─ import phys/drop_sim.py, stage1/s1_var.py, stage2/s2_var.py, stage3/s3_var.py（Warp 核与本构）
```

### vbd0 主要文件

- `fl.py`：核心库（重复平均、有限差分雅可比、LM 拟合、几何方向分类、χ² 一致性、区间、T3 验证）
- `flow.py`：F 的固定 7 步流程（`Flow` 类），agent 共用同一引擎
- `a_run.py`：agentic 流程（LLM 在 4 个决策点从封闭动作表里选，带台账）
- `f_setup.py` / `f_run.py` / `f_score.py`：场景 A、C 的观测与留出 T3、固定流程、评分
- `m_run2.py`：M1 剖面、M2 拟合（`m_run.py` 为旧版）
- `g_*.py`：G 形状辨识（三级参数化、升级检验、锁定判据）
- `v_common.py`、`v_fwd_exp.py`、`v_s4var_sm.py`、`v_mkvar.py`、`v_diag.py`：前向调度、包装、抖动来源排查
- `v0_run.py`、`v1p_run.py`、`v2p_run.py`、`v_sens.py`：噪声底、可辨识性、敏感度检验
- `pipeline.sh`、`budget.py`：无人值守总流程与 GPU 预算
- `vis_contact.py`、`viz_t3.py`：LLM 逐帧接触判别、T3 视频数据
- `vr.py`、`v_vbd.py`、`v_run.py`、`v2_cmp.py`：已放弃的 VBD 隐式求解 + 伴随路线
- `tests/`：开发时的单元测试与核对脚本
- `rules_add_*.txt`、`prog_add_*.txt`、`prompt_rev1.md`：追加进规则/进度文档的段落和用户修订

## 运行环境

- Python 3.12，NVIDIA GPU（开发机为 RTX 5880 Ada），`warp-lang` 1.17.0、NumPy、SciPy；部分脚本另需 `newton`、`trimesh`、`cma`、`matplotlib`、`imageio`
- 云电脑上的解释器：`~/miniforge3/envs/newton/bin/python`（代码里写死了这个路径，换机器要改 `vbd0/v_common.py` 等处的 `PY`）
- LLM 接口（agent0、vbd0 的 A 与接触判别）：从 `~/.r2s_api.env` 读 `OPENAI_BASE_URL`、`OPENAI_API_KEY`，只在进程内读取，**不在仓库里**

## 不在仓库里的东西

只上传了源码和文档（`*.py *.sh *.md *.txt *.json` 等，单文件 < 400 KB）。以下没有上传：

- **数据**：PokeFlex 原始 take、`phys/takes/*.npz`（导出的 take、帧、网格 `dice_mesh_d22.npz`）、各 stage 的 `out/`（例如前向要用的 `stage4/out/mesh_g5.npz` 或 `stage5/out/mesh_g5.npz`、轨迹 npz）、`vbd0/cache`、`vbd0/run`、各种结果 npz
- 场景真值（`*/scenarios/secret/` 等）、访问令牌、API 配置
- T6、T7 相关文件
- `runs/`、`logs/`、`refs/`（其它会话的运行记录）

所以克隆下来的代码要跑前向，还需要把上面的数据产物放到对应位置（或从 PokeFlex 原始数据按 `phys/export_*.py` → stage1–5 的脚本重新生成）。
