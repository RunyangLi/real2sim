"""Stage 4 GPU budget from out/timing.log: sequential GPU runs summed; drop runs, which ran three at a time, counted as the wall-clock span of each drop set."""
import re, json, os
OUT = os.path.expanduser("~/r2s_pokeflex/stage4/out"); rows = []
for ln in open(f"{OUT}/timing.log"):
    m = re.match(r"s4_runs\.py (\S+) (.*?)\| (\d+) s \|.*\| (\d\d):(\d\d)\s*$", ln.strip())
    if m:
        mode, what, sec, hh, mm = m.group(1), m.group(2).strip(), int(m.group(3)), int(m.group(4)), int(m.group(5))
        rows.append(dict(mode=mode, what=what, sec=sec, end=hh * 3600 + mm * 60 + 59))
seq = [r for r in rows if r["mode"] != "drop"]; dr = {}
for r in rows:
    if r["mode"] == "drop":
        dr.setdefault(r["what"].split()[0], []).append(r)
spans = {k: max(r["end"] for r in v) - min(r["end"] - r["sec"] for r in v) for k, v in dr.items()}
res = dict(sequential_runs=len(seq), sequential_h=sum(r["sec"] for r in seq) / 3600, drop_sets={k: dict(n=len(v), gpu_sum_h=sum(r["sec"] for r in v) / 3600, wall_h=spans[k] / 3600) for k, v in dr.items()})
res["total_h"] = res["sequential_h"] + sum(spans.values()) / 3600
by = {}
for r in seq:
    key = r["what"].split()[0] if r["mode"] == "take" else r["mode"]
    by[key] = by.get(key, 0) + r["sec"] / 3600
res["by_name_h"] = {k: round(v, 3) for k, v in by.items()}
json.dump(res, open(f"{OUT}/budget4.json", "w"), indent=1); print(json.dumps(res))
