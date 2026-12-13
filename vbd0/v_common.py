"""agent0 common layer: paths, PID ledger, GPU memory query, forward-job client with cache (no stage code imported here).
Every process started by agent0 is written to run/pids.txt; nothing else is ever signalled."""
import os, sys, json, time, hashlib, subprocess, numpy as np
HOME = os.path.expanduser("~/r2s_pokeflex"); A0 = HOME + "/vbd0"; RUN = A0 + "/run"; CACHE = A0 + "/cache"; SCEN = A0 + "/scenarios"
PY = os.path.expanduser("~/miniforge3/envs/newton/bin/python"); SIG_S = 0.0025; MASS = 0.140
for d_ in (RUN, CACHE, SCEN, RUN + "/jobs", RUN + "/logs"):
    os.makedirs(d_, exist_ok=True)
MOCK = os.environ.get("A0_MOCK") == "1"


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o)))


def pidlog(pid, what):
    open(RUN + "/pids.txt", "a").write(f"{pid}\t{time.strftime('%Y-%m-%d %H:%M:%S')}\t{what}\n")


def gpu_mem():
    """(free MiB, used MiB, total MiB) of GPU 0."""
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split("\n")[0].split(",")
    used, tot = float(o[0]), float(o[1]); return tot - used, used, tot


def mesh_file(V):
    V = np.asarray(V, float); h = hashlib.sha1(np.round(V, 9).tobytes()).hexdigest()[:16]; fn = f"{CACHE}/mesh_{h}.npy"
    if not os.path.exists(fn):
        np.save(fn, V)
    return fn


def job_key(job):
    return hashlib.sha1(json.dumps(job, sort_keys=True, default=lambda o: np.round(np.asarray(o, float), 10).tolist()).encode()).hexdigest()[:20]


def make_job(take, V, mat, R, t, traj, zf=0.0, rod_shift=0.0):
    """One forward = one take, one instance. traj: npz with tips, axes (the trajectory the caller believes in)."""
    return dict(take=int(take), V=mesh_file(V), mat={k: float(v) for k, v in sorted(mat.items())}, R=np.round(np.asarray(R, float), 10).tolist(), t=np.round(np.asarray(t, float), 10).tolist(),
                traj=traj, zf=float(zf), rod_shift=float(rod_shift))


class Counter:
    def __init__(self):
        self.n = 0; self.cached = 0; self.gpu_s = 0.0


def run_forwards(jobs, tag, counter=None, max_par=4):
    """Runs the jobs (cached by content), at most max_par single-instance processes at a time, fewer when free GPU memory (minus 4 GB) does not allow it.
    -> list of dict(np.load) in the order of jobs. Appends one line per job to run/gpu.log."""
    if MOCK:
        raise RuntimeError("no mock"); return None(jobs, tag, counter)
    keys = [job_key(j) for j in jobs]; outs = [f"{CACHE}/fw_{k}.npz" for k in keys]; todo = [i for i in range(len(jobs)) if not os.path.exists(outs[i])]
    todo = [i for n_, i in enumerate(todo) if keys[i] not in [keys[j] for j in todo[:n_]]]; running = {}; t_wait = 0.0; est_fn = RUN + "/vram_est.json"
    while todo or running:
        for i in [i for i, p in running.items() if p.poll() is not None]:
            p = running.pop(i)
            if p.returncode != 0 or not os.path.exists(outs[i]):
                raise RuntimeError(f"forward {keys[i]} failed (exit {p.returncode}); see run/logs/{keys[i]}.log")
        est = json.load(open(est_fn))["mib"] if os.path.exists(est_fn) else 2048.0; free = gpu_mem()[0]
        can = int((free - 4096.0) // est)
        if todo and len(running) < max_par and can >= 1:
            i = todo.pop(0); jf = f"{RUN}/jobs/{keys[i]}.json"; json.dump(dict(jobs[i], out=outs[i], tag=tag), open(jf, "w"))
            p = subprocess.Popen([PY, A0 + "/v_fwd_exp.py", jf], stdout=open(f"{RUN}/logs/{keys[i]}.log", "w"), stderr=subprocess.STDOUT, cwd=A0); pidlog(p.pid, f"v_fwd_exp {keys[i]} {tag}"); running[i] = p
            time.sleep(8.0)                                                                       # let it allocate before the next memory check
            continue
        if todo and not running and can < 1:
            t_wait += 10.0; open(RUN + "/wait.log", "a").write(f"{time.strftime('%H:%M:%S')} waiting for GPU memory: free {free:.0f} MiB, need {est + 4096:.0f}\n"); time.sleep(10.0); continue
        time.sleep(1.0)
    res = []
    for i, j in enumerate(jobs):
        res.append(dict(np.load(outs[i])))
    done_before = set(l.split("\t")[0] for l in open(RUN + "/gpu.log")) if os.path.exists(RUN + "/gpu.log") else set()
    with open(RUN + "/gpu.log", "a") as g:
        for i, Z in enumerate(res):
            fresh = keys[i] not in done_before; done_before.add(keys[i])
            g.write(f"{keys[i]}\t{'run' if fresh else 'cache'}\tT{jobs[i]['take']}\t{float(Z['wall']) if fresh else 0.0:.1f}\t{tag}\t{time.strftime('%m-%d %H:%M:%S')}\n")
            if counter is not None:
                counter.n += 1; counter.cached += 0 if fresh else 1; counter.gpu_s += float(Z["wall"]) if fresh else 0.0
    if t_wait:
        open(RUN + "/wait.log", "a").write(f"waited {t_wait:.0f} s in total for tag {tag}\n")
    return res
