"""Stage 0.0.1: record the current state (code versions, mesh, step, contact settings, data files) and what the raw take folders hold."""
import os, json, glob, hashlib, subprocess, numpy as np
P = os.path.expanduser("~/r2s_pokeflex/phys"); D = os.path.expanduser("~/pokeflex_work/data"); out = {}
md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()
out["code_md5"] = {f: md5(f"{P}/{f}") for f in ["unified_sim.py", "unified_run.py", "drop_sim.py", "drop_data.py", "drop_eval.py", "poke_real.py", "poke_obj.py",
                                               "export_take.py", "export_frames.py", "export_tracks.py", "drop_prep.py", "physid.py", "agent_loop.py"] if os.path.exists(f"{P}/{f}")}
out["git"] = subprocess.run(["git", "-C", P, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or "not a git repository"
out["takes_md5"] = {os.path.basename(f): md5(f) for f in sorted(glob.glob(f"{P}/takes/*.npz"))}
M = np.load(f"{P}/takes/dice_mesh_u9.npz"); out["mesh_u9"] = dict(nodes=len(M["V"]), tets=len(M["T"]), tris=len(M["tri"]), H_mm=(1e3 * M["H"]).round(2).tolist(), RAD_mm=1e3 * float(M["RAD"]))
r = json.load(open(f"{D}/FoamDice_T1/robot_data.json")); out["robot_json"] = dict(n=len(r), keys=sorted(r[0].keys()), frames=[r[0].get("frame"), r[-1].get("frame")],
    shapes={k: np.array(v).shape for k, v in r[0].items() if not isinstance(v, str)})
out["robot_json_first"] = {k: (np.round(np.array(v, float), 4).tolist() if not isinstance(v, str) else v) for k, v in r[0].items()}
tree = {}
for root, dirs, files in os.walk(f"{D}/FoamDice_T1"):
    rel = os.path.relpath(root, D); ext = {}
    for f in files:
        e = os.path.splitext(f)[1]; ext[e] = ext.get(e, 0) + 1
    tree[rel] = dict(files=len(files), ext=ext, sample=sorted(files)[:3])
out["T1_tree"] = tree
hits = []
for base in [os.path.expanduser("~/pokeflex_data"), D, os.path.expanduser("~/Downloads")]:
    for root, dirs, files in os.walk(base):
        for f in files:
            if os.path.splitext(f)[1].lower() in (".stl", ".step", ".stp", ".iges", ".csv", ".bag", ".mcap", ".log", ".txt", ".md", ".yaml", ".yml") and "kinect" not in root:
                hits.append(os.path.join(root, f))
out["other_files"] = hits[:80]
out["readme"] = open(os.path.expanduser("~/pokeflex_data/readme.md")).read() if os.path.exists(os.path.expanduser("~/pokeflex_data/readme.md")) else None
out["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
os.makedirs(os.path.expanduser("~/r2s_pokeflex/stage0/out"), exist_ok=True)
json.dump(out, open(os.path.expanduser("~/r2s_pokeflex/stage0/out/status.json"), "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
