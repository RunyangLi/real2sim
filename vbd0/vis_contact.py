"""vbd0: can the LLM tell, from rendered images of the poke alone, which frames have stick-cube force interaction?
  python vis_contact.py render            -> out/vis_contact/frames/{view}_{k:02d}.png  (truth T3, every 2nd frame, 2 camera views, no force plot, no labels)
  python vis_contact.py ping              -> one image call to check that the model takes images
  python vis_contact.py ask MODE          -> MODE single (one frame) | pair (previous frame + frame); out/vis_contact/answers_{MODE}.jsonl
  python vis_contact.py score             -> out/vis_contact/score.json
Ground truth (never shown to the model): contact = truth z force > 0.5 N at that frame. API key read from ~/.r2s_api.env inside the process only, never printed or written."""
import os, sys, json, time, base64, urllib.request, urllib.error, numpy as np
A0 = os.path.expanduser("~/r2s_pokeflex/vbd0"); OUT = A0 + "/out/vis_contact"; os.makedirs(OUT + "/frames", exist_ok=True)
MODEL = os.environ.get("A_MODEL", "gpt-6.1-sol"); THR = 0.5
VIEWS = {"v1": (18, -62), "v2": (4, 28)}
PROMPT = ("These images come from a simulation of a thin dark rod poking a soft foam cube that rests on a table. "
          "The rod moves down onto the top of the cube, presses into it, and lifts off again, several times. "
          "Decide for the LAST image whether the rod is in contact with the cube and pressing on it at that instant (force interaction), "
          "or not touching it (no force). A dent left in the foam after the rod has lifted is not contact. "
          'Answer with one JSON object only: {"contact": true|false, "confidence": <0..1>, "reason": "<one short sentence>"}')


def load():
    Z = dict(np.load(A0 + "/out/viz_t3_A.npz")); tl = Z["tri"]; cen = Z["cen"]; X = np.cumsum(Z["X_truth"].astype(np.int64), 0) * 2e-5 + cen
    return X, tl, Z["tip"][::2].astype(float), Z["ax"][::2].astype(float), Z["F_truth"][::2].astype(float)


def render():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    X, tl, tip, axv, F = load(); c0 = X[0].mean(0); light = np.array([0.3, -0.5, 0.8]); light /= np.linalg.norm(light)
    for v, (el, az) in VIEWS.items():
        for k in range(len(X)):
            P = 1e3 * (X[k] - c0); n = np.cross(P[tl[:, 1]] - P[tl[:, 0]], P[tl[:, 2]] - P[tl[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True)
            sh = 0.35 + 0.6 * np.clip(n @ light, 0, 1); col = np.stack([sh * 0.93, sh * 0.86, sh * 0.70, np.ones_like(sh)], 1)
            fig = plt.figure(figsize=(5.12, 4.0), dpi=100); ax = fig.add_axes([0, 0, 1, 1], projection="3d"); ax.add_collection3d(Poly3DCollection(P[tl], facecolors=col, edgecolors="none"))
            a0 = 1e3 * (tip[k] - c0); ln = max((128.0 - a0[2]) / axv[k][2], 5.0) if axv[k][2] > 0.05 else 60.0; a1 = a0 + ln * axv[k]
            ax.plot([a0[0], a1[0]], [a0[1], a1[1]], [a0[2], a1[2]], "-", color="0.15", lw=6, solid_capstyle="butt")
            L = 95; ax.set_xlim(-L, L); ax.set_ylim(-L, L); ax.set_zlim(-85, 105); ax.set_box_aspect((1, 1, 1)); ax.view_init(el, az); ax.set_axis_off()
            fig.savefig(f"{OUT}/frames/{v}_{k:02d}.png", dpi=100); plt.close(fig)
    json.dump(dict(F=F.tolist(), contact=(F > THR).tolist(), thr_N=THR, views=VIEWS, frame_step_s=2 / 30.0), open(OUT + "/truth.json", "w"))
    print("rendered", len(X) * len(VIEWS), "frames; contact frames", int((F > THR).sum()), "of", len(F))


def _env():
    env = {}
    for line in open(os.path.expanduser("~/.r2s_api.env")):
        line = line.strip(); line = line[7:] if line.startswith("export ") else line
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1); env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def llm(content, timeout=300):
    env = _env(); base = env["OPENAI_BASE_URL"].rstrip("/"); hdr = {"Content-Type": "application/json", "Authorization": "Bearer " + env["OPENAI_API_KEY"]}
    for k in ("no_proxy", "NO_PROXY"):
        if k in env:
            os.environ[k] = env[k]
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "temperature": 0}
    def post(b):
        req = urllib.request.Request(base + "/chat/completions", data=json.dumps(b).encode(), headers=hdr)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]
    try:
        return post(body)
    except urllib.error.HTTPError as e:
        msg = e.read()[:300].decode("utf-8", "replace")
        if e.code == 400 and "temperature" in msg:
            body.pop("temperature"); return post(body)
        raise RuntimeError(f"HTTP {e.code} {msg}")


def img(path):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode()}}


def parse(t):
    a, b = t.find("{"), t.rfind("}"); o = json.loads(t[a:b + 1]); return dict(contact=bool(o["contact"]), confidence=float(o.get("confidence", np.nan)), reason=str(o.get("reason", ""))[:200])


def ask(mode):
    T = json.load(open(OUT + "/truth.json")); n = len(T["F"]); fn = f"{OUT}/answers_{mode}.jsonl"; done = set()
    if os.path.exists(fn):
        done = {(d["view"], d["k"]) for d in map(json.loads, open(fn)) if "contact" in d}
    f = open(fn, "a"); fails = 0
    for v in VIEWS:
        for k in range(n):
            if (v, k) in done or (mode == "pair" and k == 0):
                continue
            c = [{"type": "text", "text": PROMPT + (" The first image is the previous frame (1/15 s earlier), the second is the current frame." if mode == "pair" else "")}]
            if mode == "pair":
                c.append(img(f"{OUT}/frames/{v}_{k - 1:02d}.png"))
            c.append(img(f"{OUT}/frames/{v}_{k:02d}.png")); t0 = time.time()
            try:
                txt = llm(c); d = dict(view=v, k=k, **parse(txt), s=round(time.time() - t0, 1))
            except Exception as e:
                fails += 1; d = dict(view=v, k=k, error=str(e)[:300])
                if fails >= 5:
                    f.write(json.dumps(d) + "\n"); print("5 failures, stop:", d["error"]); return
            f.write(json.dumps(d, ensure_ascii=False) + "\n"); f.flush(); print(mode, v, k, d.get("contact"), d.get("confidence"), "truth", T["contact"][k], flush=True)


def score():
    T = json.load(open(OUT + "/truth.json")); F = np.array(T["F"]); y = np.array(T["contact"]); out = {}
    for mode in ("single", "pair"):
        fn = f"{OUT}/answers_{mode}.jsonl"
        if not os.path.exists(fn):
            continue
        R = [d for d in map(json.loads, open(fn)) if "contact" in d]; res = {}
        for v in list(VIEWS) + ["all"]:
            rr = [d for d in R if v == "all" or d["view"] == v]; p = np.array([d["contact"] for d in rr]); t = np.array([y[d["k"]] for d in rr]); f = np.array([F[d["k"]] for d in rr])
            tp = int((p & t).sum()); tn = int((~p & ~t).sum()); fp = int((p & ~t).sum()); fn_ = int((~p & t).sum())
            wrong = [dict(view=d["view"], k=d["k"], F=round(float(F[d["k"]]), 2), said=d["contact"], conf=d["confidence"], reason=d["reason"]) for d in rr if d["contact"] != y[d["k"]]]
            res[v] = dict(n=len(rr), accuracy=(tp + tn) / max(len(rr), 1), tp=tp, tn=tn, fp=fp, fn=fn_, recall=tp / max(tp + fn_, 1), specificity=tn / max(tn + fp, 1),
                          acc_clear=float(np.mean([pp == tt for pp, tt, ff in zip(p, t, f) if ff == 0 or ff > 5])) if len(rr) else None,
                          acc_edge=float(np.mean([pp == tt for pp, tt, ff in zip(p, t, f) if 0 < ff <= 5])) if any(0 < ff <= 5 for ff in f) else None, wrong=wrong)
        out[mode] = res
    json.dump(out, open(OUT + "/score.json", "w"), ensure_ascii=False, indent=1)
    for m, r in out.items():
        for v, s in r.items():
            print(m, v, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in s.items() if k != "wrong"})


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "render":
        render()
    elif a == "ping":
        X = sorted(os.listdir(OUT + "/frames"))[0]
        try:
            print("reply:", llm([{"type": "text", "text": 'Describe this image in five words, then reply with the JSON {"ok": true}.'}, img(f"{OUT}/frames/{X}")])[:200], "| model", MODEL)
        except Exception as e:
            print("PING FAILED:", str(e)[:300])
    elif a == "ask":
        ask(sys.argv[2])
    elif a == "score":
        score()
