#!/usr/bin/env bash
# 整个实验的队列，一次只跑一个（官方代码每个进程固定占 60% 显存，没法并行）：
#   第一轮   0 号相机，5 个物体 × {orig, freeze, ffd}
#   重复     2 个物体、0 号相机，orig 和 ffd 各再跑一遍，估计“同一条命令跑两次差多少”
#   第二轮   相机 2、5、7、10，5 个物体 × {orig, ffd}，按相机依次跑
# 已有 performance.json 的自动跳过，所以中断后重新执行这个脚本即可接着跑。
cd "$(dirname "$0")"
say() { echo "=== $1 $(date '+%F %T')"; }
say ROUND1_START
CAMS="0" ARMS="orig freeze ffd" bash run_arms.sh
say ROUND1_DONE
OBJS="CHICKEN_NESTING BIRD_RATTLE" CAMS="0" ARMS="orig_r2 ffd_r2" bash run_arms.sh
say REPEATS_DONE
for c in 2 5 7 10; do
  CAMS="$c" ARMS="orig ffd" bash run_arms.sh
  say "ROUND2_CAM${c}_DONE"
done
say ALL_ROUNDS_DONE
