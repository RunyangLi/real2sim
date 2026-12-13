"""vbd0 copy of agent0/a0_obs.py: reads the public files of an agent0 scenario (read-only; nothing is written into agent0/). Never opens scenarios/secret."""
import os, json, numpy as np
from v_common import *
AGS = HOME + "/agent0/scenarios"


def split_by_force(Fz, thr=4.0, pre=5, post=4, minlen=4):
    """Same rule as the project's split_by_force (phys), copied so that the observation side needs no simulation imports."""
    on = (Fz - np.median(Fz)) > thr; runs, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            if j - i + 1 >= minlen:
                runs.append((max(i - pre, 0), min(j + post, len(on) - 1)))
            i = j + 1
        else:
            i += 1
    return runs


def load_take_obs(d, n, P):
    """Reader with the conventions of the project's load_take (tip, axis, force in the simulation frame; table at z = 0)."""
    D = np.load(f"{d}/FoamDice_T{n}.npz"); P = np.asarray(P, float); y_floor = float(D["ext"][0, 1]) * 1e-3; tip = D["WT"][:, :3, 3].astype(float) @ P.T; tip[:, 2] -= y_floor
    F = D["F"][:, :3].astype(float) @ P.T; ax = D["WT"][:, :3, 2].astype(float) @ P.T; pts = np.load(f"{d}/FoamDice_T{n}_frames.npz")["pts"].astype(float)
    runs = split_by_force(F[:, 2]); free = np.abs(F[:, 2]) < 1.0; return dict(take=n, tips=tip, axes=ax, F=F, pts=pts, runs=runs, free=free, nf=len(tip))


def onsets(tk):
    """G3: per poke, straight line through (axial travel, F_z) for the loading samples between 5 % and 40 % of the peak (60 % if fewer than 3), extrapolated to zero force.
    -> list of dict(p world point of the stick end at zero force, k frame index just before, poke index, slope N/m, n samples)."""
    out = []
    for j, (i0, i1) in enumerate(tk["runs"]):
        F = tk["F"][i0:i1 + 1, 2]; kp = int(np.argmax(F)); pk = F[kp]; u = tk["axes"][i0:i0 + kp + 1].mean(0); u = u / np.linalg.norm(u); tips = tk["tips"][i0:i0 + kp + 1]
        a = (tips - tips[0]) @ u; a = a if a[-1] > 0 else -a
        for hi in (0.40, 0.60, 0.80):
            m = (F[:kp + 1] >= 0.05 * pk) & (F[:kp + 1] <= hi * pk)
            if m.sum() >= 3:
                break
        if m.sum() < 2:
            continue
        sl, ic = np.polyfit(a[m], F[:kp + 1][m], 1); a0 = -ic / sl; p = np.array([np.interp(a0, a, tips[:, c]) for c in range(3)])
        if a0 < a[0]:
            p = tips[0] + (a0 - a[0]) * (tips[1] - tips[0]) / max(a[1] - a[0], 1e-9)
        kb = i0 + int(np.searchsorted(a, a0)) - 1; out.append(dict(p=p, k=max(kb, i0), poke=j, slope=float(sl), n=int(m.sum()), a0=float(a0)))
    return out


def load_scene(sc, level="L1", root=None):
    root = AGS if root is None else root; pub = json.load(open(f"{root}/{sc}/public.json")); d = f"{root}/{sc}/{level}"; takes = {n: load_take_obs(d, n, pub["P"]) for n in pub["takes_fit"] + [pub["take_holdout"]]}
    for n, tk in takes.items():
        tk["onsets"] = onsets(tk)
    Z = np.load(pub["topology"]); return dict(pub=pub, takes=takes, T=Z["T"], tri=Z["tri"], V_init=np.load(pub["mesh_init"]), sc=sc, level=level)
