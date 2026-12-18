# real2worlds2real（云电脑 `~/real2worlds2real`）

云电脑上的 `~/real2worlds2real` 是上游公开仓库的一个稀疏检出，只检出了 `real2sim/` 子目录（约 358 MB，大部分是 `assets/` 和 `third_party/`）。这里不复制整份上游代码，只记录能把它原样还原出来所需的东西：

| 文件 | 内容 |
|---|---|
| `local_changes.patch` | 云电脑上相对上游的全部本地改动（`git diff`，3 个文件，+40/−10） |
| `modified/real2sim/src/real2sim_harness/` | 这 3 个文件改动后的完整版本 |
| `LICENSE.upstream` | 上游的 MIT 许可证（上面 3 个文件来自上游，按 MIT 保留版权声明） |

- 上游：https://github.com/real2worlds2real/real2worlds2real
- 云电脑检出的提交：`576cbd561ad1853ee90b9a4c331d3029ee499687`（2026-11-27，"Add real robot demos to the repository homepage (#2)"）
- 稀疏检出路径：`real2sim`
- 云电脑上没有未跟踪的源码文件（被忽略的只有 `__pycache__`、`*.egg-info` 和两个 tetgen 临时文件）

## 还原

```bash
git clone --filter=blob:none --sparse https://github.com/real2worlds2real/real2worlds2real.git ~/real2worlds2real
cd ~/real2worlds2real
git sparse-checkout set real2sim
git checkout 576cbd561ad1853ee90b9a4c331d3029ee499687
git apply /path/to/this/folder/local_changes.patch
```

之后按仓库根目录的 `setup_r2s.sh` 安装（conda 环境 `r2s`，`pip install -e '.[vision,video,fitting]'`），`r2s_preflight.sh` 预检，`run_object.sh` / `resume_object.sh` 运行或续跑。API key 只在终端里通过环境变量传入，不写进任何文件。

## 本地改动说明

1. `camera.py`（`solve_pnp`）：`cv2.solvePnP` 抛出的 `cv2.error` 不是 `ValueError`/`RuntimeError`，没被捕获时会让整个 agent 会话中止；现在转成 `ValueError`，作为一次失败的工具调用返回给 agent（例如只给了 5 个非共面点，而 DLT 初值需要至少 6 个）。
2. `project_inspection.py`（`configure`）：新版 Codex 从 `$CODEX_HOME/tmp/arg0*/` 启动沙箱辅助程序；把 `codex/home` 设为 deny 会让 bwrap 无法进入该目录，所有工具都跑不起来。API key 模式下这个目录里没有凭据，所以只在 ChatGPT 账号模式（`auth_dir` 存在）时保持 deny。
3. `task_execution.py`（`sandbox_command`）：云电脑是非特权容器，bubblewrap 不能挂载新的 procfs；先探测一次，能挂就用 `--proc /proc`，不能就退回只读绑定宿主的 `/proc`。文件系统、网络和环境变量的限制不变，只是工具能看到宿主的进程列表。
