#!/usr/bin/env python
"""把 run_arms.sh 的输出汇成表，并把小文件拷到一个可以打包带走的目录。

    python collect.py --out_root ~/vx/mono/out --dst ~/vx/mono/results

写出：
  <dst>/mono_runs.csv          每次运行一行：predictions.json（辨识出的参数）+ performance.json（官方评测）里的标量
  <dst>/mono_per_frame.csv     performance.json 里按帧给的量（键名以数字结尾的），长表
  <dst>/runs/<物体>/cam<NN>/run_<臂>/   predictions.json performance.json run_info.json，
                               以及 mesh_ffd_small.npz（格点偏移、网格节点和单元；不含每个粒子的嵌入）
"""
import argparse, csv, glob, json, os, re, shutil

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out_root", default="~/vx/mono/out")
ap.add_argument("--dst", default="~/vx/mono/results")
a = ap.parse_args()
out_root, dst = os.path.expanduser(a.out_root), os.path.expanduser(a.dst)
os.makedirs(dst, exist_ok=True)


def flat(d, pre=""):
    """嵌套字典里的标量和短数字列表 → 平铺的 {键: 数}。"""
    r = {}
    for k, v in d.items():
        k = f"{pre}{k}"
        if isinstance(v, dict):
            r.update(flat(v, k + "."))
        elif isinstance(v, (int, float, str, bool)) or v is None:
            r[k] = v
        elif isinstance(v, (list, tuple)) and 0 < len(v) <= 4 and all(isinstance(x, (int, float)) for x in v):
            for i, x in enumerate(v):
                r[f"{k}[{i}]"] = x
    return r


rows, frames = [], []
for edir in sorted(glob.glob(os.path.join(out_root, "*", "cam*", "run_*"))):
    obj, cam, arm = edir.split(os.sep)[-3:]
    row = dict(object=obj, cam=int(cam[3:]), arm=arm[4:])
    files = {n: os.path.join(edir, n) for n in ("run_info.json", "predictions.json", "performance.json")}
    row["finished"] = int(os.path.isfile(files["performance.json"]))
    sub = os.path.join(dst, "runs", obj, cam, arm)
    os.makedirs(sub, exist_ok=True)
    for n, p in files.items():
        if not os.path.isfile(p):
            continue
        shutil.copy2(p, sub)
        d = json.load(open(p))
        if n == "run_info.json":
            row.update({k: d[k] for k in ("exit", "seconds", "code", "flags") if k in d})
        elif n == "predictions.json":
            row.update(flat(d, "pred."))
        else:
            for k, v in flat(d).items():
                m = re.fullmatch(r"(.*?)[ _]?(\d+)", k)
                if m and isinstance(v, (int, float)):
                    frames.append(dict(object=obj, cam=row["cam"], arm=row["arm"], metric=m.group(1), frame=int(m.group(2)), value=v))
                else:
                    row[f"perf.{k}"] = v
    init_metrics = os.path.join(os.path.dirname(edir), "appearance_init", "metrics.json")
    if os.path.isfile(init_metrics):
        row.update(flat(json.load(open(init_metrics)), "init."))
    npz = os.path.join(edir, "mesh_ffd.npz")
    if os.path.isfile(npz):
        z = np.load(npz)
        diag = float(np.linalg.norm(z["nodes0"].max(0) - z["nodes0"].min(0)))
        move = np.linalg.norm(z["nodes"] - z["nodes0"], axis=1)
        row.update({"ffd.lattice": int(z["n"]), "ffd.n_nodes": len(z["nodes0"]), "ffd.n_tets": len(z["tets"]),
                    "ffd.node_move_max_pct_diag": 100 * move.max() / diag, "ffd.node_move_median_pct_diag": 100 * float(np.median(move)) / diag})
        np.savez_compressed(os.path.join(sub, "mesh_ffd_small.npz"), **{k: z[k] for k in ("n", "lo", "hi", "dC", "nodes0", "nodes", "tets", "h")})
    rows.append(row)

keys = []
for r in rows:
    keys += [k for k in r if k not in keys]
with open(os.path.join(dst, "mono_runs.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
if frames:
    with open(os.path.join(dst, "mono_per_frame.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(frames[0]))
        w.writeheader()
        w.writerows(frames)
print(f"{len(rows)} runs ({sum(r['finished'] for r in rows)} finished) -> {dst}/mono_runs.csv; columns: {len(keys)}")
