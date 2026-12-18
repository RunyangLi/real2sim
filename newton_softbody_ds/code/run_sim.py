"""Stage 3/4 simulation driver (resumable, several processes may run in parallel on disjoint shards).
usage: python run_sim.py [--split train,test2] [--shape B_foam_dice] [--limit N] [--shard i/n] [--reserve_gb X] [--out DIR]
Per group: pilot (median material) -> replay all materials -> checks -> one retry with a new seed for rejected
materials -> sim.h5/config.yaml per segment; run/done/<group>.json marks completion; failed.csv lists final rejects."""
import os, sys, json, time, argparse, fcntl, traceback, numpy as np
from common import ROOT, gpu_free_mib, log_pid, progress
import sim_group as SG

ap = argparse.ArgumentParser()
ap.add_argument("--split", default=""); ap.add_argument("--shape", default=""); ap.add_argument("--kind", default="")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--shard", default="0/1")
ap.add_argument("--reserve_gb", type=float, default=0.0); ap.add_argument("--seg_mb", type=float, default=8.0)
ap.add_argument("--out", default=f"{ROOT}/dataset"); ap.add_argument("--gpu_need_mib", type=int, default=6000)
a = ap.parse_args()
log_pid("run_sim " + " ".join(sys.argv[1:]))
RUN = f"{ROOT}/run"; os.makedirs(f"{RUN}/done", exist_ok=True); os.makedirs(f"{RUN}/locks", exist_ok=True)
plan = json.load(open(f"{ROOT}/plan.json")); groups = plan["groups"]
if a.split:
    groups = [g for g in groups if g["split"] in a.split.split(",")]
if a.shape:
    groups = [g for g in groups if g["shape"] in a.shape.split(",")]
if a.kind:
    groups = [g for g in groups if g["kind"] in a.kind.split(",")]
k, n = map(int, a.shard.split("/")); groups = groups[k::n]
if a.limit:
    groups = groups[:a.limit]
safe = lambda gid: gid.replace("/", "__")


def stop(msg):
    open(f"{RUN}/STOP", "a").write(f"{time.strftime('%F %T')}\t{msg}\n"); print("STOP", msg, flush=True); sys.exit(3)


def locked_append(path, line):
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX); f.write(line); fcntl.flock(f, fcntl.LOCK_UN)


def free_bytes():
    s = os.statvfs(ROOT); return s.f_bavail * s.f_frsize


def wait_gpu():
    while gpu_free_mib() < a.gpu_need_mib + 4096:
        time.sleep(30)


if not os.path.exists(f"{ROOT}/failed.csv"):
    locked_append(f"{ROOT}/failed.csv", "group_id,split,shape,interaction,material_slot,material_split,reason_first,reason_retry\n")
todo = [g for g in groups if not os.path.exists(f"{RUN}/done/{safe(g['id'])}.json")]
print(f"{len(todo)} groups to do (of {len(groups)})", flush=True)
for gi, g in enumerate(todo):
    if os.path.exists(f"{RUN}/STOP"):
        print("STOP file present, exiting", flush=True); sys.exit(3)
    lock = f"{RUN}/locks/{safe(g['id'])}"
    try:
        os.mkdir(lock)
    except FileExistsError:
        continue
    if os.path.exists(f"{RUN}/done/{safe(g['id'])}.json"):
        continue
    remaining = sum(len(x["materials"]) for x in todo[gi:]) / max(n, 1)
    need = a.reserve_gb * 1e9 + remaining * a.seg_mb * 1e6 * 1.25
    if free_bytes() < max(20e9, need):
        stop(f"disk: free {free_bytes() / 1e9:.1f} GB < needed {need / 1e9:.1f} GB (reserve {a.reserve_gb} GB + remaining sim x1.25)")
    wait_gpu(); t0 = time.time()
    try:
        r = SG.run_group(g, g["materials"], a.out, retry_seed=0, cache_dir=f"{RUN}/pilot/{safe(g['id'])}")
    except Exception as e:
        traceback.print_exc(); r = dict(status="exception: " + repr(e)[:200], failed=[(m["slot"], "exception") for m in g["materials"]], segments=[])
    first = dict(r["failed"]); frac = len(first) / len(g["materials"]); segs = list(r["segments"]); final = {}
    if first:
        retry_mats = [m for m in g["materials"] if m["slot"] in first]
        try:
            r2 = SG.run_group(g, retry_mats, a.out, retry_seed=1, cache_dir=f"{RUN}/pilot/{safe(g['id'])}_retry1")
        except Exception as e:
            traceback.print_exc(); r2 = dict(failed=[(m["slot"], "exception") for m in retry_mats], segments=[])
        final = dict(r2["failed"]); segs += r2["segments"]
        for m in retry_mats:
            if m["slot"] in final:
                locked_append(f"{ROOT}/failed.csv", f"{g['id']},{g['split']},{g['shape']},{g['interaction']},{m['slot']},{m['split']},"
                                                   f"{first[m['slot']]},{final[m['slot']]}\n")
    dt = time.time() - t0
    info = dict(id=g["id"], n_materials=len(g["materials"]), first_failed={str(k): v for k, v in first.items()},
                final_failed={str(k): v for k, v in final.items()}, n_segments=len(segs), wall_s=round(dt, 1), status=r.get("status"),
                sim_wall_s=round(r.get("wall", 0), 1), time=time.strftime('%F %T'))
    json.dump(info, open(f"{RUN}/done/{safe(g['id'])}.json", "w"))
    ok = frac <= 0.25
    progress("sim " + g["id"], dt, ok and not final, json.dumps(dict(n=len(g["materials"]), first_fail=len(first), final_fail=len(final))))
    print(time.strftime('%T'), g["id"], f"{dt:.0f}s", "first_fail", len(first), "final_fail", len(final), flush=True)
    if not ok:
        stop(f"group {g['id']}: first-attempt failure rate {frac:.2f} > 0.25 ({first})")
print("RUN_SIM_DONE", flush=True)
