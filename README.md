# real2sim / vbd0：FoamDice 几何 + 物理联合辨识（显式 FEM 版）

框架介绍见 `docs/joint_id_framework_prompt.md`，结果见 `docs/vbd0_report.md`（12 节报告）和 `docs/vbd0_contact_report.md`（LLM 逐帧接触判别）。

## 目录
- `vbd0/`：本轮代码，在云电脑上的位置是 `~/r2s_pokeflex/vbd0/`
  - `fl.py`：核心库。前向的重复平均、有限差分敏感度（雅可比）、LM 拟合、几何方向分类、一致性检验、区间、T3 验证
  - `flow.py`：F 的固定 7 步流程，也是 agent 共用的引擎（`Flow` 类，`fixed()`）
  - `a_run.py`：agentic 流程（LLM 在 4 个决策点从封闭动作表里选，带台账）；`RULES` 是发给 LLM 的规则全文
  - `f_setup.py`：建场景（A、C）的观测与留出 T3；`f_run.py`、`f_score.py`：固定流程和评分
  - `m_run2.py`：M1 剖面、M2 拟合（`m_run.py` 是修订前的旧版）
  - `g_obs.py`、`g_geom.py`、`g_run.py`、`g_score.py`、`g_diag.py`、`g_lock2.py`：G 形状辨识（三级参数化、升级检验、锁定判据）
  - `v_common.py`（前向调度与内容缓存）、`v_fwd_exp.py`（显式 FEM 前向的包装）、`v0_run.py`（噪声底）、`v1p_run.py`、`v_mkvar.py`（抖动来源排查）、`v_sens.py`、`v2p_run.py`（敏感度可用性）
  - `pipeline.sh`、`budget.py`：无人值守的总流程和 GPU 预算检查
  - `vis_contact.py`、`viz_t3.py`：逐帧接触判别、T3 视频数据
  - `vbd_legacy/`：已放弃的 VBD 隐式求解 + 伴随（numpy 参考实现 `vr.py`，Warp 版 `v_vbd.py`）
  - `tests/`：开发时的单元测试与核对脚本
- `docs/`：规则（`rules_add_*.txt` 是追加进 `vbd0_rules.md` 的各节）、进度追加段落（`prog_add_*.txt`）、用户修订（`prompt_rev1.md`）、工作日志 `NOTES.md`

## 不在这里的依赖（项目已有代码，只读）
- `stage5/s5_var.py`（显式 FEM 前向 `run_poke_v4`）、`phys/`、`agent0/`（合成场景、点云观测、`truth.json`）
- 运行环境：云电脑的 `~/miniforge3/envs/newton`（Python 3.12、Warp 1.17.0、NumPy、SciPy）
- LLM 接口配置在 `~/.r2s_api.env`（不在仓库里，代码只在进程内读取）
