import io
p = "/home/lirunyang/r2s_pokeflex/docs/PROJECT_STATE.md"; s = open(p, encoding="utf-8").read()
add = """- 2026-12-11（vbd0）：VBD 隐式 + 伴随试过，与显式解的卸载段力和刚体姿态对不上，且慢 50–80 倍，已放弃，求解器仍为显式 FEM（数值设置不变）。
  抖动来源【仿真】：选择性质量缩放（去掉后三次运行间力 rms 差 0.187 → 0.004 N，但与参考解差 0.61 N）；滞回硬阈值和跨戳累积会放大它。
  敏感度改用有限差分 + 重复平均；H 的敏感度在 R = 8 下对半差仍有 43.5%，V2' 关卡不过，按用户指示继续跑完 M、F、A（场景 A、C）。
  结果【仿真】：M2 在 120 次前向内不收敛，区间过窄；F 场景 C 通过，场景 A 力与形状冲突且三个对齐量都解释不了（G 的形状协方差比实际误差小一个数量级）；agentic 只完成 1 次。GPU 预算超出 1.64 h。
  代码 vbd0/fl.py、flow.py、a_run.py 等；报告 docs/vbd0_report.md。
  待办：是否换用不做质量缩放的设置；区间计入抖动与未收敛；G 的形状协方差要反映真实误差；拟合收敛预算；A 的其余重复。
"""
k = s.find("## 12. 勘误"); assert k > 0
s = s[:k].rstrip("\n") + "\n" + add + "\n" + s[k:]; open(p, "w", encoding="utf-8").write(s); print("PROJECT_STATE updated")
