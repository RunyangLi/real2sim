"""agent0 P3 orchestrator: the same engine, tools and judgments as the fixed flow; the policy is an LLM that picks one action per call from a closed table.
    python orchestrator.py ping                 one test call
    python orchestrator.py SC LEVEL [RUN]       one scenario (tag SC_LEVEL_agent[RUN])
The API key is read from ~/.r2s_api.env inside this process only; it is never printed or written. Ledger: out/TAG/llm_ledger.jsonl (no headers, no key)."""
import os, sys, json, time, hashlib, urllib.request, urllib.error, numpy as np
from a0_common import *
import a0_engine as E, a0_phys as PH

MODEL = os.environ.get("A0_MODEL", "gpt-6.1-sol"); MAX_CALLS = 40; MAX_FWD = 80; TEMP = 0.2

RULES = """You steer a geometry-and-material identification of a soft foam dice (about 156 mm, 0.140 kg) from synthetic observations: per frame about 3000 unordered surface points (noise 2.5 mm), the force on a poking stick at 30 fps, and the stick pose. A finite-element model is fitted. You choose ONE action per turn from a closed table; all tools, thresholds and judgments are executed by code and cannot be changed. You never see the ground truth or the held-out take.

Five rules:
R1 admission - an observable may be used for geometry only if it barely changes when the material is perturbed within its prior range (checked by code when you include it). G1, G3, G4, G6 are default observables and are accepted with their admission result reported; G2 and G5 are accepted only if they pass.
R2 lock - the geometry is fitted first and locked when the criteria pass: (c1) >= 95 % of the observed patch area has a held-out mean residual within +-0.5 mm, (c2) >= 90 % of observed surface nodes have a std <= 0.5 mm, (c3) contact-onset points agree with the surface to 0.5 mm rms after removing their common offset, (c4) support gap <= 0.3 mm, (c5) no inverted element. request_lock with force=true locks anyway and marks the result as not passing.
R3 physics - after the lock the material is fitted. A parameter may be freed only if its expected relative standard error is <= 20 % and its response is not a near-duplicate (|cos| >= 0.95) of an already freed parameter; otherwise it stays at its prior value.
R4 unlock - geometry may be changed after the lock only if the attribution shows a geometry-only share >= 20 % of the residual and a principal direction with z >= 2, and the re-fit is confirmed by an admitted geometric observable (held-out residual rms grows by <= 0.05 mm and the direction moves by >= 2 std). Force residuals never change geometry directly.
R5 propagation - geometric uncertainty is carried into the parameter intervals (done by code at the end).

States and actions:
geometry: set_level{level:1|2} (1 = three axis scales, 2 = plus a 4x4x4 free-form lattice); include{obs:G1..G6}; remove{obs}; set_reg{region:top|bottom|sides|all, strength:0.01..100} (lattice smoothness multiplier); fit_geometry{}; request_lock{force:false|true}.
  Observables: G1 points of frames without contact; G2 points far from the stick in contact frames; G3 contact onset points; G4 support on the table; G5 free space swept by the stick before contact; G6 mass (density only).
  Level 2 is warranted when, after level 1, held-out patches with |mean residual| > 0.5 mm cover >= 5 % of the observed area (report field frac_over).
physics: free{param}; fix{param}; fit_physics{}; run_attribution{}; finish{}. Parameters: hmu (plateau stress sigma_p), ha (eps_p), hh (hysteresis H), hs (hysteresis exponent s), g1 (fast Prony amplitude).
attributed (after run_attribution): propose_geometry_hypothesis{direction:int, region, confirm:obs} (one round only); release_alignment{name:rod|time|table} (allowed only if its share >= 20 % and is the largest of the three); declare_unidentifiable{param}; free; fix; fit_physics; run_attribution; finish.
  Alignment quantities: rod = offset of the stick end along its axis, time = time offset of the force, table = table height.

Costs in forwards (one forward = one simulated take): the first include runs the admission test (7); the first physics action computes sensitivities (22); fit_physics uses up to 40; the first run_attribution uses up to 20. Budget: 80 forwards and 40 turns. An action that does not fit the budget is rejected. Call finish before the budget runs out; material parameters you never fitted stay at their prior values.

Answer with ONE JSON object and nothing else:
{"action": "...", "params": {...}, "hypothesis": "one sentence: why this action", "prediction": {"metric": "<a key of metrics, or a new key the action will produce>", "direction": "up|down|same", "low": <number>, "high": <number>}, "unchanged": ["<metric keys that should not change by more than 5 %>"]}"""


def _env():
    env = {}
    for line in open(os.path.expanduser("~/.r2s_api.env")):
        line = line.strip()
        if line.startswith("export "):
            line = line[7:]
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1); env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def llm(messages, timeout=300):
    """-> reply text. Raises on failure. Nothing of the request headers is logged."""
    env = _env(); base = env["OPENAI_BASE_URL"].rstrip("/"); hdr = {"Content-Type": "application/json", "Authorization": "Bearer " + env["OPENAI_API_KEY"]}
    for k in ("no_proxy", "NO_PROXY"):
        if k in env:
            os.environ[k] = env[k]
    def post(body):
        req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(), headers=hdr)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]
    try:
        return post({"model": MODEL, "messages": messages, "temperature": TEMP})
    except urllib.error.HTTPError as e:
        msg = e.read()[:200].decode("utf-8", "replace")
        if e.code == 400 and "temperature" in msg:
            return post({"model": MODEL, "messages": messages})
        raise RuntimeError(f"LLM call failed: HTTP {e.code} {msg}")


def rnd(o):
    if isinstance(o, float):
        return float(f"{o:.4g}")
    if isinstance(o, dict):
        return {k: rnd(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rnd(v) for v in o]
    if isinstance(o, np.ndarray):
        return rnd(o.tolist())
    if isinstance(o, (np.floating, np.integer)):
        return rnd(o.item())
    return o


def slim(res):
    """Tool result without bulky arrays."""
    if not isinstance(res, dict):
        return res
    return {k: (slim(v) if isinstance(v, dict) else v) for k, v in res.items() if k not in ("cov", "rows", "cost_hist", "dm_per_dir") and not (isinstance(v, list) and len(v) > 12)}


def parse(txt):
    a = txt.find("{"); b = txt.rfind("}")
    if a < 0 or b < 0:
        raise ValueError("no JSON object")
    o = json.loads(txt[a:b + 1]); assert isinstance(o.get("action"), str); o.setdefault("params", {}); return o


def run(sc, level, run_idx=""):
    tag = f"{sc}_{level}_agent{run_idx}"; eng = E.Engine(sc, level, tag=tag, budget=MAX_FWD); led = open(eng.out + "/llm_ledger.jsonl", "a"); calls = 0; rejected = 0; npred = 0; nhit = 0; last = None; fails = 0
    def W(**kw):
        led.write(json.dumps(kw, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)) + "\n"); led.flush()
    while eng.state != "done" and calls < MAX_CALLS:
        user = json.dumps(rnd(dict(turn=calls + 1, turns_left=MAX_CALLS - calls, state=eng.summary(), metrics=eng.metrics, last_result=last)), ensure_ascii=False, default=float); calls += 1
        try:
            txt = llm([{"role": "system", "content": RULES}, {"role": "user", "content": user}])
        except Exception as e:
            W(call=calls, error=str(e)[:300]); fails += 1
            if fails >= 3:
                break
            time.sleep(5); continue
        try:
            o = parse(txt)
        except Exception as e:
            rejected += 1; last = dict(ok=False, reason=f"reply was not the required JSON object: {e}"); W(call=calls, state=eng.state, input_sha1=hashlib.sha1(user.encode()).hexdigest()[:12], input_chars=len(user), output=txt[:1500], guard="rejected", reason=last["reason"]); continue
        res = eng.act(o["action"], o["params"] if isinstance(o["params"], dict) else {}, "llm"); rejected += 0 if res["ok"] else 1; pred = o.get("prediction") or {}; chk = None
        if res["ok"] and isinstance(pred, dict) and pred.get("metric"):
            m = pred["metric"]; v = eng.metrics.get(m); b = res["before"].get(m)
            if v is None and isinstance(res.get("result"), dict):
                v = res["result"].get(m.split(".")[-1])
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                try:
                    inr = float(pred.get("low", -np.inf)) <= v <= float(pred.get("high", np.inf))
                except (TypeError, ValueError):
                    inr = False
                d = pred.get("direction"); dok = True if b is None or d not in ("up", "down", "same") else (v > b if d == "up" else v < b if d == "down" else abs(v - b) <= 0.05 * max(abs(b), 1e-12))
                npred += 1; nhit += int(inr and dok); chk = dict(metric=m, value=v, before=b, in_range=bool(inr), direction_ok=bool(dok), fulfilled=bool(inr and dok))
            else:
                chk = dict(metric=m, value=None, fulfilled=None, note="metric not produced")
        unch = [dict(metric=m, ok=bool(m in eng.metrics and m in res["before"] and abs(eng.metrics[m] - res["before"][m]) <= 0.05 * max(abs(res["before"][m]), 1e-12))) for m in (o.get("unchanged") or []) if isinstance(m, str)] if res["ok"] else []
        last = dict(action=o["action"], ok=res["ok"], reason=res.get("reason"), result=slim(res.get("result")))
        W(call=calls, state=res and eng.state, input_sha1=hashlib.sha1(user.encode()).hexdigest()[:12], input_chars=len(user), input_state=json.loads(user)["state"]["state"], output=o, guard="ok" if res["ok"] else "rejected", reason=res.get("reason"),
          result=rnd(slim(res.get("result"))), prediction_check=chk, unchanged_check=unch, forwards=eng.cnt.n)
    forced = eng.state != "done"
    if forced:
        eng.finish()
    r = eng.result; r["llm"] = dict(provider="OpenAI-compatible endpoint configured in ~/.r2s_api.env", model=MODEL, calls=calls, rejected=rejected, predictions=npred, fulfilled=nhit, api_failures=fails, finish_forced=forced, temperature=TEMP)
    jdump(r, eng.out + "/result.json"); print(json.dumps(dict(tag=tag, llm=r["llm"], mat=r["mat"], released=r["released"], forwards=r["forwards"]), default=float)); return r


if __name__ == "__main__":
    pidlog(os.getpid(), "orchestrator " + " ".join(sys.argv[1:]))
    if sys.argv[1] == "ping":
        try:
            print("reply:", llm([{"role": "user", "content": 'Reply with the JSON object {"ok": true} only.'}])[:120], "| model", MODEL)
        except Exception as e:
            print("PING FAILED:", str(e)[:300])
    else:
        run(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
