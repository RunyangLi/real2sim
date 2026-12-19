#!/usr/bin/env python
"""逐次迭代比较几次运行的日志（run_arms.sh 写的 <物体>_cam<NN>_<臂>.log）。

    python compare_logs.py --logs ~/vx/mono/out_check/logs --obj CHICKEN_NESTING --cam 0 --arms freeze2 freeze3 ffd0

从每行 "[camNN][iter i/n] Flow: ..., Dist: ..., ..." 里取出各个量，两两给出：
每个量在所有迭代上的最大绝对差，以及第一次出现不同的迭代。
"""
import argparse, itertools, os, re

ap = argparse.ArgumentParser()
ap.add_argument("--logs", default="~/vx/mono/out_check/logs")
ap.add_argument("--obj", default="CHICKEN_NESTING")
ap.add_argument("--cam", type=int, default=0)
ap.add_argument("--arms", nargs="+", default=["freeze2", "freeze3", "ffd0"])
a = ap.parse_args()

line_re = re.compile(r"\[iter (\d+)/\d+\] (Flow: .*?)(?: \[\d\d/\d\d |$)")
runs = {}
for arm in a.arms:
    p = os.path.join(os.path.expanduser(a.logs), f"{a.obj}_cam{a.cam:02d}_{arm}.log")
    rows = {}
    for ln in open(p, errors="replace"):
        m = line_re.search(ln)
        if m:
            rows[int(m.group(1))] = {k.strip(): float(v) for k, v in (kv.split(":") for kv in m.group(2).split(","))}
    runs[arm] = rows
    last = rows[max(rows)] if rows else {}
    print(f"{arm}: {len(rows)} iterations; last: " + ", ".join(f"{k} {v:g}" for k, v in last.items()))

for x, y in itertools.combinations(a.arms, 2):
    its = sorted(set(runs[x]) & set(runs[y]))
    keys = list(runs[x][its[0]]) if its else []
    first = next((i for i in its if any(runs[x][i][k] != runs[y][i][k] for k in keys)), None)
    worst = {k: max(abs(runs[x][i][k] - runs[y][i][k]) for i in its) for k in keys}
    print(f"\n{x} vs {y}: {len(its)} common iterations; first iteration with any printed difference: {first}")
    print("  max |difference|: " + ", ".join(f"{k} {v:g}" for k, v in worst.items()))
