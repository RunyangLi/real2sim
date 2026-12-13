"""vbd0 A: agentic flow. Same engine, tools, judgments and thresholds as the fixed flow (flow.py); an LLM picks the action at the four decision points from a closed table.
    python a_run.py ping            one test call
    python a_run.py SC REP          scenario SC, repeat REP -> out/a_{SC}_r{REP}/ (result.json, llm_ledger.jsonl, events.jsonl)
The API key is read from ~/.r2s_api.env inside this process only (as agent0/orchestrator.py); it is never printed or written. The ledger holds no headers and no key.
The LLM never sees the truth, scenarios/secret, scenarios/holdout or the T3 result."""
import os, sys, json, time, hashlib, urllib.request, urllib.error, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
from v_common import *
import fl, flow
MODEL = os.environ.get("A_MODEL", "gpt-6.1-sol"); TEMP = 0.2; CAPS = dict(DP1=6, DP2=6, DP3=4, DP4=12); RUN_CAP = 700; NAMES = fl.NAMES

RULES = """You steer one identification run of a soft foam dice (about 156 mm, 0.140 kg) from synthetic observations: the z force on a poking stick (30 fps, two takes T1 and T2, noise level about 0.25 N per frame) and surface point clouds that were already turned into shape estimates. The forward model is an explicit finite-element simulation; one simulated take is one "forward". Every tool, threshold and judgment is executed by code and cannot be changed. You never see the ground truth or the held-out take. You decide only at four decision points, one action per turn, from a closed table.

DP1 shape: two shape estimates exist, from the same tool with different data: "default" (frames without contact, support face, mass) and "far" (plus points far from the stick in contact frames). In each, the level (1 = three axis scales, 2 = 14-handle cage, 3 = 4x4x4 lattice) was chosen by a noise-calibrated escalation test (a level is used only if its held-out gain exceeds the 95 % quantile of a pure-noise null distribution). Actions: show_shape{variant}; choose_shape{variant}. principal_sd_mm = rms node displacement of one standard deviation along each of the 6 principal directions of the shape covariance.
DP2 material: candidate parameters sig_eq (equilibrium plateau stress), ep (plateau strain), H (hysteresis), s (hysteresis exponent), g1 (fast relaxation amplitude). You see the one-dimensional profiles of a validation study (force rms at -20 % / +20 % in units of the noise level; identifiable = both >= 2), the expected relative standard errors at the start point (all free / each alone), the SNR of each sensitivity and the cosine similarity of the responses. Actions: fit_material{free:[names]} (Levenberg-Marquardt from the current point, up to 100 forwards, cached forwards are free); accept{} (only after at least one fit). Unfreed parameters stay at their current value. Two consecutive fits without a >= 1 % cost decrease end DP2.
DP3 geometry: after the material fit the code computes, for each of the 6 principal shape directions k, rho_k = information the force adds relative to the shape data (after removing what the material can compensate), mimic_k = share of the direction's force response the material can imitate, snr_k of its sensitivity, delta_sd_k = the correction the force asks for alone (in standard deviations), and a class: determined (rho >= 1), partial (0.1 <= rho < 1), undetermined (rho < 0.1), unusable (snr < 2). Only determined or partial directions may be handed to the force. Actions: check_directions{dirs:[k...]} (shows the consistency test without committing); commit{dirs:[k...]} (empty list = keep the shape). Consistency: delta' Sigma_g^-1 delta <= chi-square 95 % quantile for that many directions. Consistent -> shape data and force are merged along these directions, the material is refitted once, everything is locked. Inconsistent -> conflict -> DP4.
DP4 conflict: alignment quantities that could explain a force/shape conflict: rod (stick end offset along its axis), time (time offset of the force), table (table height). Actions: diagnostic{name: onset_offset | poke_residuals | alignment_share} (onset_offset: per poke the force-onset time offset sim - obs, their common offset and correlation with poke speed; poke_residuals: per poke mean and rms force residual; alignment_share: share of the residual each quantity explains by linear estimate, with the estimate and its s.e., costs about 8-16 forwards); release{names:[one or two of rod,time,table]} (frees them with the material, refits, redoes the consistency test; resolved = consistent and every released quantity >= 2 s.e. from zero; otherwise restored); give_up{} (reports the conflict as unexplained, shape unchanged). Two consecutive releases that do not lower chi2 end DP4 as unexplained.

Answer with ONE JSON object and nothing else:
{"action": "...", "params": {...}, "hypothesis": "one sentence: why this action", "prediction": {"metric": "<a metric key you were shown, or a key the action returns>", "direction": "up|down|same", "low": <number>, "high": <number>}, "unchanged": ["<metric keys that should not change by more than 5 %>"]}"""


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
    if isinstance(o, (float, np.floating)):
        return float(f"{float(o):.4g}") if np.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): rnd(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rnd(v) for v in o]
    if isinstance(o, np.ndarray):
        return rnd(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def parse(txt):
    a = txt.find("{"); b = txt.rfind("}")
    if a < 0 or b < 0:
        raise ValueError("no JSON object")
    o = json.loads(txt[a:b + 1]); assert isinstance(o.get("action"), str); o.setdefault("params", {})
    if not isinstance(o["params"], dict):
        o["params"] = {}
    return o


class Agent:
    def __init__(self, sc, rep):
        self.f = flow.Flow(sc, f"a_{sc}_r{rep}"); self.led = open(self.f.out + "/llm_ledger.jsonl", "a"); self.calls = {k: 0 for k in CAPS}; self.rej = 0; self.npred = 0; self.nhit = 0; self.fails = 0
        self.decisions = {}

    def W(self, **kw):
        self.led.write(json.dumps(rnd(kw), ensure_ascii=False) + "\n"); self.led.flush()

    def ask(self, dp, info, last):
        """One LLM call. -> parsed object or None (failure / bad JSON, already counted)."""
        user = json.dumps(rnd(dict(decision_point=dp, calls_left_here=CAPS[dp] - self.calls[dp], forwards_used=fl.CNT.n - self.f.n0, forward_budget=RUN_CAP, metrics=self.f.metrics(), info=info, last_result=last)), ensure_ascii=False)
        self.calls[dp] += 1
        try:
            txt = llm([{"role": "system", "content": RULES}, {"role": "user", "content": user}])
        except Exception as e:
            self.fails += 1; self.W(dp=dp, call=self.calls[dp], error=str(e)[:300])
            if self.fails >= 3:
                raise RuntimeError("LLM calls failed 3 times: " + str(e)[:200])
            time.sleep(10); return None, user
        try:
            return parse(txt), user
        except Exception as e:
            self.rej += 1; self.W(dp=dp, call=self.calls[dp], input_sha1=hashlib.sha1(user.encode()).hexdigest()[:12], input_chars=len(user), output=txt[:1500], guard="rejected", reason=f"not the required JSON: {e}"); return None, user

    def judge_pred(self, o, before, after, result):
        pred = o.get("prediction") or {}; chk = None
        if isinstance(pred, dict) and pred.get("metric"):
            m = str(pred["metric"]); v = after.get(m)
            if v is None and isinstance(result, dict):
                v = result.get(m.split(".")[-1]) if not isinstance(result.get(m.split(".")[-1]), (dict, list)) else None
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                try:
                    inr = float(pred.get("low", -np.inf)) <= v <= float(pred.get("high", np.inf))
                except (TypeError, ValueError):
                    inr = False
                b = before.get(m); d = pred.get("direction"); dok = True if b is None or d not in ("up", "down", "same") else (v > b if d == "up" else v < b if d == "down" else abs(v - b) <= 0.05 * max(abs(b), 1e-12))
                self.npred += 1; self.nhit += int(inr and dok); chk = dict(metric=m, value=v, before=b, in_range=bool(inr), direction_ok=bool(dok), fulfilled=bool(inr and dok))
            else:
                chk = dict(metric=m, value=None, fulfilled=None, note="metric not produced")
        unch = [dict(metric=m, ok=bool(m in after and m in before and isinstance(after[m], (int, float)) and abs(after[m] - before[m]) <= 0.05 * max(abs(before[m]), 1e-12))) for m in (o.get("unchanged") or []) if isinstance(m, str)]
        return chk, unch

    def log_act(self, dp, user, o, ok, reason, result, before):
        after = self.f.metrics(); chk, unch = self.judge_pred(o, before, after, result) if ok else (None, [])
        self.W(dp=dp, call=self.calls[dp], input_sha1=hashlib.sha1(user.encode()).hexdigest()[:12], input_chars=len(user), output=o, guard="ok" if ok else "rejected", reason=reason, result=result, prediction_check=chk, unchanged_check=unch,
               forwards=fl.CNT.n - self.f.n0)
        if not ok:
            self.rej += 1

    # ---------------------------------------------------------------- decision points
    def dp1(self):
        opts = self.f.shape_options(); info = {v: {k: x for k, x in o.items() if k not in ("levels",)} for v, o in opts.items()}; last = None
        while self.calls["DP1"] < CAPS["DP1"]:
            o, user = self.ask("DP1", info, last)
            if o is None:
                continue
            a = o["action"]; v = o["params"].get("variant"); before = self.f.metrics()
            if a in ("show_shape", "choose_shape") and v not in opts:
                last = dict(ok=False, reason=f"variant must be one of {list(opts)}"); self.log_act("DP1", user, o, False, last["reason"], None, before); continue
            if a == "show_shape":
                last = dict(ok=True, result=opts[v]); self.log_act("DP1", user, o, True, None, opts[v], before); continue
            if a == "choose_shape":
                self.f.set_shape(v); self.decisions["DP1"] = dict(variant=v, same_as_fixed=v == "default"); self.log_act("DP1", user, o, True, None, dict(chosen=v), before); return
            last = dict(ok=False, reason=f"unknown action {a} at DP1"); self.log_act("DP1", user, o, False, last["reason"], None, before)
        self.f.set_shape("default"); self.decisions["DP1"] = dict(variant="default", same_as_fixed=True, fallback=True); self.W(dp="DP1", fallback="call cap reached: fixed rule (default)")

    def dp2(self):
        info = self.f.material_info(); last = None; fits = 0; noimp = 0; prev = None
        while self.calls["DP2"] < CAPS["DP2"]:
            o, user = self.ask("DP2", info, last)
            if o is None:
                continue
            a = o["action"]; before = self.f.metrics()
            if a == "fit_material":
                fr = o["params"].get("free"); fr = [fr] if isinstance(fr, str) else fr
                if not isinstance(fr, list) or not fr or any(k not in NAMES for k in fr):
                    last = dict(ok=False, reason=f"free must be a non-empty list of {list(NAMES)}"); self.log_act("DP2", user, o, False, last["reason"], None, before); continue
                if fl.CNT.n - self.f.n0 + 100 > RUN_CAP:
                    last = dict(ok=False, reason="forward budget"); self.log_act("DP2", user, o, False, last["reason"], None, before); continue
                r = self.f.fit_material(fr); fits += 1; imp = prev is None or r["cost"] < 0.99 * prev; noimp = 0 if imp else noimp + 1; prev = r["cost"] if prev is None else min(prev, r["cost"])
                last = dict(ok=True, result=r); self.log_act("DP2", user, o, True, None, r, before)
                if noimp >= 2:
                    self.W(dp="DP2", forced="two consecutive fits without improvement: accept"); break
                continue
            if a == "accept":
                if fits == 0:
                    last = dict(ok=False, reason="accept needs at least one fit"); self.log_act("DP2", user, o, False, last["reason"], None, before); continue
                self.log_act("DP2", user, o, True, None, dict(accepted=True), before); break
            last = dict(ok=False, reason=f"unknown action {a} at DP2"); self.log_act("DP2", user, o, False, last["reason"], None, before)
        if fits == 0:
            fr = [k for k in NAMES if self.f.m1["ident"][k]]; self.f.fit_material(fr); self.W(dp="DP2", fallback="no fit within the call cap: fixed rule (M1-identifiable parameters)")
        fx = [k for k in NAMES if self.f.m1["ident"][k]]; self.decisions["DP2"] = dict(free=self.f.free, fits=fits, same_as_fixed=sorted(self.f.free) == sorted(fx))

    def dp3(self):
        rows = self.f.classify(); ok_dirs = [r["k"] for r in rows if r["cls"] in ("determined", "partial")]; info = dict(directions=rows, allowed=ok_dirs); last = None
        while self.calls["DP3"] < CAPS["DP3"]:
            o, user = self.ask("DP3", info, last)
            if o is None:
                continue
            a = o["action"]; before = self.f.metrics(); ds = o["params"].get("dirs", [])
            try:
                ds = sorted(set(int(x) for x in (ds if isinstance(ds, list) else [ds])))
            except (TypeError, ValueError):
                ds = None
            if a in ("check_directions", "commit") and (ds is None or any(k not in ok_dirs for k in ds)):
                last = dict(ok=False, reason=f"dirs must be a subset of the allowed directions {ok_dirs}"); self.log_act("DP3", user, o, False, last["reason"], None, before); continue
            if a == "check_directions":
                c = fl.consistency(self.f.cl, ds); res = dict(dirs=ds, chi2=c["chi2"], thr=c["thr"], consistent=c["consistent"], delta_sd=c["delta"]); last = dict(ok=True, result=res); self.log_act("DP3", user, o, True, None, res, before); continue
            if a == "commit":
                self.decisions["DP3"] = dict(dirs=ds, same_as_fixed=ds == ok_dirs); self.log_act("DP3", user, o, True, None, dict(committed=ds), before); return ds
            last = dict(ok=False, reason=f"unknown action {a} at DP3"); self.log_act("DP3", user, o, False, last["reason"], None, before)
        self.decisions["DP3"] = dict(dirs=ok_dirs, same_as_fixed=True, fallback=True); self.W(dp="DP3", fallback="call cap reached: fixed rule"); return ok_dirs

    def dp4(self, dirs, c):
        info = dict(dirs=dirs, chi2=c["chi2"], chi2_thr=c["thr"], delta_sd=c["delta"]); last = None; best = c["chi2"]; noimp = 0; tried = []
        while self.calls["DP4"] < CAPS["DP4"]:
            o, user = self.ask("DP4", info, last)
            if o is None:
                continue
            a = o["action"]; before = self.f.metrics()
            if a == "diagnostic":
                nm = o["params"].get("name")
                if nm not in ("onset_offset", "poke_residuals", "alignment_share"):
                    last = dict(ok=False, reason="unknown diagnostic"); self.log_act("DP4", user, o, False, last["reason"], None, before); continue
                r = self.f.diagnostic(nm); last = dict(ok=True, result=r); self.log_act("DP4", user, o, True, None, r, before); continue
            if a == "release":
                nm = o["params"].get("names"); nm = [nm] if isinstance(nm, str) else nm
                if not isinstance(nm, list) or not 1 <= len(nm) <= 2 or any(x not in flow.ALIGN for x in nm):
                    last = dict(ok=False, reason="names: one or two of rod, time, table"); self.log_act("DP4", user, o, False, last["reason"], None, before); continue
                if fl.CNT.n - self.f.n0 + 120 > RUN_CAP:
                    last = dict(ok=False, reason="forward budget"); self.log_act("DP4", user, o, False, last["reason"], None, before); continue
                r = self.f.release(nm, dirs); tried.append(dict(q=nm, chi2=r.get("chi2"), consistent=r.get("consistent"), significant=r.get("significant"), estimates=r.get("estimates")))
                last = dict(ok=True, result=r); self.log_act("DP4", user, o, True, None, r, before)
                if r.get("resolved"):
                    self.decisions["DP4"] = dict(tried=[t["q"] for t in tried], resolved_by=nm); return dict(dirs=dirs, chi2=c["chi2"], thr=c["thr"], tried=tried, resolved_by=nm)
                ch = r.get("chi2"); noimp = 0 if (ch is not None and ch < best) else noimp + 1; best = min(best, ch) if ch is not None else best
                if noimp >= 2:
                    self.W(dp="DP4", forced="two consecutive releases without improvement: unexplained"); break
                continue
            if a == "give_up":
                self.log_act("DP4", user, o, True, None, dict(unexplained=True), before); break
            last = dict(ok=False, reason=f"unknown action {a} at DP4"); self.log_act("DP4", user, o, False, last["reason"], None, before)
        self.decisions["DP4"] = dict(tried=[t["q"] for t in tried], resolved_by=None); return dict(dirs=dirs, chi2=c["chi2"], thr=c["thr"], tried=tried, resolved_by=None, unexplained=True)

    def run(self):
        f = self.f; self.dp1(); self.dp2(); dirs = self.dp3(); conflict = None
        if not dirs:
            f.update_and_lock([])
        else:
            c = f.check(dirs)
            if c["consistent"]:
                f.update_and_lock(dirs)
            else:
                conflict = self.dp4(dirs, c)
                if conflict.get("resolved_by"):
                    f.update_and_lock(dirs)
                else:
                    f.dirs = []; f.locked = True; f.ev("unexplained", dirs=dirs)
        llm_info = dict(provider="OpenAI-compatible endpoint configured in ~/.r2s_api.env", model=MODEL, temperature=TEMP, calls=self.calls, rejected=self.rej, predictions=self.npred, fulfilled=self.nhit, api_failures=self.fails)
        return f.finish("agentic", conflict, extra=dict(llm=llm_info, decisions=self.decisions))


if __name__ == "__main__":
    pidlog(os.getpid(), "a_run " + " ".join(sys.argv[1:]))
    if sys.argv[1] == "ping":
        try:
            print("reply:", llm([{"role": "user", "content": 'Reply with the JSON object {"ok": true} only.'}])[:120], "| model", MODEL)
        except Exception as e:
            print("PING FAILED:", str(e)[:300])
    else:
        r = Agent(sys.argv[1], sys.argv[2]).run()
        print("DONE", r["tag"], "final", {k: round(v, 5) for k, v in r["final"].items()}, "free", r["free"], "dirs", r["dirs_force"], "conflict", bool(r["conflict"]), "llm", r["llm"], "decisions", r["decisions"], "forwards", r["forwards"], "new", r["new_forwards"])
