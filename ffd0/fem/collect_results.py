#!/usr/bin/env python3
"""把 run_fem_pipeline.py 的各次运行汇总成两张表：
   fem_pipeline_metrics.csv   每次运行一行（辨识出的 E、ν、尺度，几何/轨迹/留出视角的指标）
   fem_pipeline_history.csv   每次运行每次迭代一行（损失和各参数随迭代的变化）
用法：python collect_results.py --runs ~/vx/out/fem_pipeline --out <目录> [--prefix fem_pipeline]
"""
import argparse, csv, glob, json, os, re

LOG_LINE = re.compile(r"^\s*it\s+(\d+)\s+帧\s+(\d+)\s+子步\s+(\d+)\s+loss\s+(\S+)\s+s\s+(\S+)\s+E\s+(\S+)\s+nu\s+(\S+)\s+v0\s+\[\s*(\S+)\s+(\S+)\s+(\S+?)\]\s+首次触地帧\s+(\S+)")


def history_from_log(path):
    """被中途停掉的运行没有完整的 history.csv，改从日志里每 10 次迭代打印的那一行读。"""
    out = []
    for line in open(path, errors="replace"):
        m = LOG_LINE.match(line)
        if m:
            g = m.groups()
            out.append(dict(it=int(g[0]), max_f=int(g[1]), n_sub=int(g[2]), loss=g[3], s=g[4], E=g[5], nu=g[6], v0x=g[7], v0y=g[8], v0z=g[9],
                            first_contact=-1 if g[10] == "None" else int(g[10]), from_log=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="fem_pipeline", help="输出文件名的前缀：<prefix>_metrics.csv、<prefix>_history.csv")
    a = ap.parse_args()
    runs, out = os.path.expanduser(a.runs), os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    rows, hist = [], []
    for mp in sorted(glob.glob(os.path.join(runs, "*", "metrics.json"))):
        m = json.load(open(mp))
        tag = os.path.basename(os.path.dirname(mp))
        per = {k: m.pop(k) for k in ("cd_per_frame", "iou_ref_per_frame", "iou_novel_per_frame")}
        for k in ("v0_fit", "v0_true"):
            v = m.pop(k)
            m.update({f"{k}_{ax}": v[i] for i, ax in enumerate("xyz")})
        ef = os.path.join(os.path.dirname(mp), "eval_from_log.json")     # 被中途停掉、按日志里最后的参数评测的运行
        if os.path.exists(ef):
            e = json.load(open(ef))
            m["E_logged"] = e.get("E_logged", "")
        m["run"] = tag
        m["setting"] = f"{m['geom']}_{m['opt_geom']}"
        m["cd_per_frame"] = " ".join(f"{v:.3f}" for v in per["cd_per_frame"])
        m["iou_ref_per_frame"] = " ".join(f"{v:.3f}" for v in per["iou_ref_per_frame"])
        m["iou_novel_per_frame"] = " ".join(f"{v:.3f}" for v in per["iou_novel_per_frame"])
        rows.append(m)
        hp = os.path.join(os.path.dirname(mp), "history.csv")
        lp = os.path.join(runs, "logs", tag + ".log")
        if os.path.exists(ef) and os.path.exists(lp):
            hrows = history_from_log(lp)
        elif os.path.exists(hp):
            hrows = list(csv.DictReader(open(hp)))
        else:
            hrows = []
        for r in hrows:
            r.update(run=tag, object=m["object"], video=m["video"], setting=m["setting"])
            hist.append(r)
    for fn, data in ((a.prefix + "_metrics.csv", rows), (a.prefix + "_history.csv", hist)):
        if not data:
            continue
        keys = []                      # 各次运行的列取并集，保持先出现的顺序
        for d in data:
            keys += [k for k in d if k not in keys]
        with open(os.path.join(out, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore", restval="")
            w.writeheader(); w.writerows(data)
    print(f"{len(rows)} runs, {len(hist)} history rows -> {out}")


if __name__ == "__main__":
    main()
