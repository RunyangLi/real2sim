#!/usr/bin/env python3
"""把 run_fem_pipeline.py 的各次运行汇总成两张表：
   fem_pipeline_metrics.csv   每次运行一行（辨识出的 E、ν、尺度，几何/轨迹/留出视角的指标）
   fem_pipeline_history.csv   每次运行每次迭代一行（损失和各参数随迭代的变化）
用法：python collect_results.py --runs ~/vx/out/fem_pipeline --out <目录>
"""
import argparse, csv, glob, json, os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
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
        m["run"] = tag
        m["setting"] = f"{m['geom']}_{m['opt_geom']}"
        m["cd_per_frame"] = " ".join(f"{v:.3f}" for v in per["cd_per_frame"])
        m["iou_ref_per_frame"] = " ".join(f"{v:.3f}" for v in per["iou_ref_per_frame"])
        m["iou_novel_per_frame"] = " ".join(f"{v:.3f}" for v in per["iou_novel_per_frame"])
        rows.append(m)
        hp = os.path.join(os.path.dirname(mp), "history.csv")
        if os.path.exists(hp):
            for r in csv.DictReader(open(hp)):
                r.update(run=tag, object=m["object"], video=m["video"], setting=m["setting"])
                hist.append(r)
    for fn, data in (("fem_pipeline_metrics.csv", rows), ("fem_pipeline_history.csv", hist)):
        if not data:
            continue
        keys = list(data[0].keys())
        with open(os.path.join(out, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader(); w.writerows(data)
    print(f"{len(rows)} runs, {len(hist)} history rows -> {out}")


if __name__ == "__main__":
    main()
