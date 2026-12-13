"""vbd0 F/A: the shared engine of the fixed flow (f_run.py) and the agentic flow (a_run.py). Same tools, same judgments; only the four decisions differ.
Decision points: DP1 shape (which G result: data variant default / far; the level inside it is the one the G escalation test adopted),
DP2 material (which parameters to free; fits), DP3 geometry directions handed to the force (after classification), DP4 conflict (which alignment quantity / diagnostics)."""
import os, json, time, copy, numpy as np
from v_common import *
import fl
NAMES = fl.NAMES; ALIGN = dict(rod="rod", time="tau", table="dzf"); ALIGN_INV = {v: k for k, v in ALIGN.items()}


class Flow:
    def __init__(self, sc, tag, fit_cap=100, refit_cap=60):
        self.sc, self.tag = sc, tag; self.out = f"{A0}/out/{tag}"; os.makedirs(self.out, exist_ok=True); self.obs, self.sig = fl.load_obs("noisy"); self.m1 = json.load(open(A0 + "/out/m1.json"))
        self.n0, self.c0, self.g0 = fl.CNT.n, fl.CNT.cached, fl.CNT.gpu_s; self.t0 = time.time(); self.fit_cap, self.refit_cap = fit_cap, refit_cap
        self.pt = None; self.geo = None; self.free = []; self.released = []; self.fit = None; self.cl = None; self.cons = None; self.dirs = []; self.locked = False; self.conflict = None; self.events = []; self.minfo = None
        self.elog = open(self.out + "/events.jsonl", "a")

    # ------------------------------------------------------------ bookkeeping
    def ev(self, what, **kw):
        e = dict(t=round(time.time() - self.t0, 1), what=what, forwards=fl.CNT.n - self.n0, **kw); self.events.append(e); self.elog.write(json.dumps(e, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)) + "\n"); self.elog.flush()
        print(f"[{self.tag} {e['t']:.0f}s fw {e['forwards']}] {what}", {k: v for k, v in kw.items() if k not in ("rows", "table", "cv")}, flush=True)

    def vars(self):
        return [("m", k) for k in self.free] + [("a", ALIGN[q]) for q in self.released]

    def metrics(self):
        m = {}
        if self.fit is not None:
            b = self.fit["base"]; m.update(force_rms_N=b["rms"], cost=b["cost"], rms_over_noise=b["rms"] / float(np.sqrt(np.mean([self.sig[n] ** 2 for n in (1, 2)]))))
            for i, v in enumerate(self.fit["vars"]):
                m[f"se_rel.{v[1]}" if v[0] == "m" else f"se.{ALIGN_INV[v[1]]}"] = float(self.fit["se"][i]) if len(self.fit["se"]) else None
            m.update({f"param.{k}": self.pt["p"][k] for k in NAMES}); m.update({f"align.{ALIGN_INV[q]}": fl.getv(self.pt, ("a", q)) for q in ("rod", "dzf", "tau")})
        if self.cons is not None:
            m.update(chi2=self.cons["chi2"], chi2_thr=self.cons["thr"])
        if self.cl is not None:
            for r in self.cl["rows"]:
                m[f"rho.{r['k']}"] = r["rho"]; m[f"mimic.{r['k']}"] = r["mimic"]
        return m

    # ------------------------------------------------------------ DP1 shape
    def shape_options(self):
        o = {}
        for v in ("default", "far"):
            d = f"{A0}/out/g_{self.sc}_{v}"
            if not os.path.exists(d + "/result.json"):
                continue
            r = json.load(open(d + "/result.json")); f = r["final"]
            o[v] = dict(adopted_level=r["adopted"], heldout_rms_mm=f["heldout_rms_mm"], heldout_mean_mm=f["heldout_mean_mm"], patch_ok_area=f["patch_ok_area"], support_gap_mm=f["support_gap_mm"], inverted=f["inverted"],
                        node_std_p90_mm=r["node_std_p90_mm"], lock=r["lock"], principal_sd_mm=r["mode_rms_mm"], frames_fit=r["frames_fit"], frames_far=r["frames_far"],
                        escalation={k: dict(gain=t["gain_m2"], null_q95=t["null_q95"], escalate=t["escalate"]) for k, t in r["tests"].items()},
                        levels={l: dict(heldout_rms_mm=x["heldout_rms_mm"], patch_ok_area=x["patch_ok_area"], lam=x["lam"]) for l, x in r["levels"].items()})
        return o

    def set_shape(self, variant):
        self.geo = fl.load_geo(self.sc, variant); self.pt = dict(V=self.geo["V"].copy(), p=fl.p_of_init(fl.PUB["mat_init"][self.sc]), rod=0.0, dzf=0.0, tau=0.0); self.p_prior = dict(self.pt["p"])
        self.ev("shape", variant=variant, level=self.geo["level"])

    # ------------------------------------------------------------ DP2 material
    def material_info(self):
        """Sensitivities of all five parameters at the current point (expected relative standard errors when all / each alone are free, response similarity) + the M1 profiles."""
        if self.minfo is None:
            vv = [("m", k) for k in NAMES]; jj = fl.jac(self.pt, vv, self.obs, self.sig, f"{self.tag}:minfo"); J = jj["J"]; cov = np.linalg.pinv(J.T @ J); nrm = np.linalg.norm(J, axis=0)
            cs = (J.T @ J) / np.outer(nrm, nrm); m1 = self.m1
            self.minfo = dict(se_rel_all_free={k: float(np.sqrt(max(cov[i, i], 0))) for i, k in enumerate(NAMES)}, se_rel_alone={k: float(1.0 / max(nrm[i], 1e-30)) for i, k in enumerate(NAMES)},
                              snr={k: float(jj["snr"][i]) for i, k in enumerate(NAMES)}, cos={f"{a}|{b}": float(cs[i, j]) for i, a in enumerate(NAMES) for j, b in enumerate(NAMES) if j > i},
                              m1_identifiable=m1["ident"], m1_rms_at_minus20_plus20_over_noise={k: [m1["prof"][k][2] / m1["noise_level"], m1["prof"][k][6] / m1["noise_level"]] for k in NAMES},
                              start_force_rms_N=jj["base"]["rms"], noise_level_N=float(np.sqrt(np.mean([self.sig[n] ** 2 for n in (1, 2)]))))
            self.ev("material_info", **self.minfo)
        return self.minfo

    def fit_material(self, free, cap=None):
        self.free = [k for k in NAMES if k in free]; f = fl.lm_fit(self.pt, self.vars(), self.obs, self.sig, f"{self.tag}:fit", cap=cap or self.fit_cap, p_bounds=self.p_prior); self.pt = f["pt"]; self.fit = f
        out = dict(free=self.free, released=self.released, force_rms_N=f["base"]["rms"], cost=f["base"]["cost"], params={k: self.pt["p"][k] for k in NAMES}, se=dict(zip([v[1] for v in f["vars"]], f["se"].tolist())),
                   start_rms_N=f["hist"][0]["rms"], fit_forwards=f["forwards"], steps=len(f["hist"]) - 1); self.ev("fit", **out); return out

    # ------------------------------------------------------------ steps 3-5
    def classify(self):
        self.cl = fl.classify(self.pt, self.vars(), self.geo, self.obs, self.sig, f"{self.tag}:cls"); self.ev("classify", rows=self.cl["rows"]); return self.cl["rows"]

    def check(self, dirs):
        self.cons = fl.consistency(self.cl, sorted(set(dirs))); self.ev("consistency", **self.cons); return self.cons

    def geo_change_mm(self):
        sv = np.unique(np.load(A0 + "/scenarios/tri.npy")); d = (self.pt["V"] - self.geo["V"])[sv]
        return 1e3 * float(np.sqrt((d ** 2).sum(1).mean()))

    def update_and_lock(self, dirs):
        """Consistent: merge shape data and force along these directions (MAP step with Sigma_g = I), refit the material once, lock."""
        dirs = sorted(set(dirs)); c = self.check(dirs) if dirs else dict(consistent=True, delta_comb=[])
        if dirs:
            self.pt = dict(self.pt, V=fl.apply_geo(self.pt["V"], self.geo, dirs, c["delta_comb"])); self.fit_material(self.free, cap=self.refit_cap)
        self.dirs = dirs; self.locked = True; self.ev("lock", dirs=dirs, delta_comb=c.get("delta_comb", []), geo_change_mm=self.geo_change_mm())

    # ------------------------------------------------------------ DP4 conflict
    def snapshot(self):
        return copy.deepcopy(dict(pt=self.pt, free=self.free, released=self.released, fit=self.fit, cl=self.cl, cons=self.cons))

    def restore(self, s):
        for k, v in copy.deepcopy(s).items():
            setattr(self, k, v)

    def reclassify(self):
        """After a release: residual and J_m at the new point; J_g reused from the last classification (geometry sensitivities hardly change with a small alignment shift)."""
        jm = fl.jac(self.pt, self.vars(), self.obs, self.sig, f"{self.tag}:recls"); b = jm["base"]; Jg = self.cl["Jg"]; Jm = jm["J"]; Q = np.eye(len(b["r"])) - Jm @ np.linalg.pinv(Jm); QJ = Q @ Jg
        H = Jg.T @ QJ; g = QJ.T @ b["r"]; rows = copy.deepcopy(self.cl["rows"])
        for k, r in enumerate(rows):
            r["rho"] = float(H[k, k]); r["mimic"] = float(1.0 - (QJ[:, k] @ QJ[:, k]) / max(Jg[:, k] @ Jg[:, k], 1e-30))
        self.cl = dict(self.cl, H=H, g=g, Jm=Jm, base=b, rows=rows, mvars=self.vars())

    def release(self, names, dirs):
        """Free one or two alignment quantities with the material, refit, redo steps 3-5 on the same directions. Resolved: consistent and every released quantity >= 2 s.e. from zero."""
        s = self.snapshot(); self.released = list(dict.fromkeys(self.released + [n for n in names if n in ALIGN])); prev = self.cons["chi2"] if self.cons else None
        try:
            self.fit_material(self.free, cap=self.fit_cap)
        except RuntimeError as e:
            self.restore(s); self.ev("release_failed", names=names, err=str(e)[:200]); return dict(ok=False, resolved=False, reason=str(e)[:200])
        self.reclassify(); c = fl.consistency(self.cl, dirs); est = {}
        for i, v in enumerate(self.fit["vars"]):
            if v[0] == "a":
                est[ALIGN_INV[v[1]]] = dict(value=fl.getv(self.pt, v), se=float(self.fit["se"][i]), z=float(abs(fl.getv(self.pt, v)) / max(self.fit["se"][i], 1e-30)), unit="ms" if v[1] == "tau" else "mm")
        sig_ok = all(est[n]["z"] >= 2.0 for n in names if n in est); res = dict(ok=True, names=names, chi2=c["chi2"], thr=c["thr"], chi2_before=prev, consistent=c["consistent"], significant=sig_ok, estimates=est,
                                                                             resolved=bool(c["consistent"] and sig_ok), force_rms_N=self.fit["base"]["rms"])
        self.ev("release", **res)
        if res["resolved"]:
            self.cons = c
        else:
            self.restore(s)
        return res

    def diagnostic(self, name):
        b = self.fit["base"]; tau = self.pt.get("tau", 0.0); out = dict(name=name)
        if name in ("onset_offset", "poke_residuals"):
            rows = []
            for n in (1, 2):
                Fs = fl.shift(b["Fm"][n], tau); Fo = self.obs[n]; tr = np.load(fl.PUB["setup"][str(n)]["traj"]); ax = tr["axes"]; tp = tr["tips"]
                for (i0, i1) in fl.PUB["setup"][str(n)]["runs"]:
                    i1 = min(i1, len(Fo) - 1); seg = slice(i0, i1 + 1)
                    def onset(F):
                        for i in range(i0 + 1, i1 + 1):
                            if F[i] > 0.5 and F[i - 1] <= 0.5:
                                return (i - 1 + (0.5 - F[i - 1]) / (F[i] - F[i - 1])) / fl.FPS
                        return np.nan
                    to, ts = onset(Fo), onset(Fs); i = int(min(max(round(to * fl.FPS), i0 + 1), i1)) if np.isfinite(to) else i0 + 1; v = float(abs((tp[i] - tp[i - 1]) @ ax[i])) * fl.FPS
                    d = Fs[seg] - Fo[seg]; rows.append(dict(take=n, frames=[i0, i1], onset_offset_ms=1e3 * (ts - to), speed_mm_s=1e3 * v, mean_resid_N=float(d.mean()), rms_resid_N=float(np.sqrt((d ** 2).mean())), peak_obs_N=float(Fo[seg].max())))
            off = np.array([r["onset_offset_ms"] for r in rows]); sp = np.array([r["speed_mm_s"] for r in rows]); ok = np.isfinite(off)
            out.update(pokes=rows, common_offset_ms=float(np.nanmean(off)), offset_sd_ms=float(np.nanstd(off)), corr_offset_speed=float(np.corrcoef(off[ok], sp[ok])[0, 1]) if ok.sum() > 2 else None)
        elif name == "alignment_share":
            jj = fl.jac(self.pt, [("a", "rod"), ("a", "dzf"), ("a", "tau")], self.obs, self.sig, f"{self.tag}:ashare", b=b); Jm = self.cl["Jm"] if self.cl is not None else self.fit["J"]
            Q = np.eye(len(b["r"])) - Jm @ np.linalg.pinv(Jm); r = b["r"]; rr = float(r @ r); sh = {}
            for i, q in enumerate(("rod", "dzf", "tau")):
                u = Q @ jj["J"][:, i]; uu = float(u @ u); c = float(u @ r)
                sh[ALIGN_INV[q]] = dict(share=c * c / max(uu * rr, 1e-30), linear_estimate=-c / max(uu, 1e-30), se=1.0 / np.sqrt(max(uu, 1e-30)), unit="ms" if q == "tau" else "mm", snr=float(jj["snr"][i]))
            out.update(shares=sh)
        self.ev("diagnostic", **out); return out

    # ------------------------------------------------------------ step 7
    def finish(self, policy, conflict=None, extra=None):
        und = [r["k"] for r in self.cl["rows"] if r["cls"] in ("undetermined", "unusable")] if self.cl is not None else []; cov = fl.inflate(self.fit["cov"], self.cl, und) if self.cl is not None else self.fit["cov"]
        iv = fl.interval(self.pt, self.fit["vars"], cov); iv0 = fl.interval(self.pt, self.fit["vars"], self.fit["cov"]); t3 = fl.t3_check(self.pt, self.tag)
        np.save(self.out + "/shape_final.npy", self.pt["V"])
        res = dict(tag=self.tag, scenario=self.sc, policy=policy, shape=dict(variant=self.geo["variant"], level=self.geo["level"], g_dir=self.geo["dir"]), free=self.free, fixed=[k for k in NAMES if k not in self.free],
                   prior=self.p_prior, final=self.pt["p"], align={ALIGN_INV[q]: fl.getv(self.pt, ("a", q)) for q in ("rod", "dzf", "tau")}, released=self.released, interval=iv, interval_data_only=iv0,
                   classification=self.cl["rows"] if self.cl is not None else None, dirs_force=self.dirs, consistency=self.cons, conflict=conflict, locked=self.locked, geo_change_mm=self.geo_change_mm(),
                   force_rms_N=self.fit["base"]["rms"], t3=t3, forwards=fl.CNT.n - self.n0, new_forwards=(fl.CNT.n - self.n0) - (fl.CNT.cached - self.c0), gpu_s=fl.CNT.gpu_s - self.g0, wall_s=time.time() - self.t0)
        if extra:
            res.update(extra)
        jdump(res, self.out + "/result.json"); self.ev("finish", t3=t3, conflict=conflict, run_forwards=res["forwards"], new=res["new_forwards"]); return res


def fixed(sc, tag, control=False):
    """The fixed seven-step flow (F1). control=True: scenario control (no geometry correction: shape -> material -> output)."""
    f = Flow(sc, tag); f.set_shape("default"); free = [k for k in NAMES if f.m1["ident"][k]]; f.fit_material(free)
    if control:
        f.locked = True; return f.finish("fixed-control")
    rows = f.classify(); dirs = [r["k"] for r in rows if r["cls"] in ("determined", "partial")]; conflict = None
    if not dirs:
        f.update_and_lock([])
    else:
        c = f.check(dirs)
        if c["consistent"]:
            f.update_and_lock(dirs)
        else:
            conflict = dict(dirs=dirs, chi2=c["chi2"], thr=c["thr"], tried=[], resolved_by=None)
            for q in ("rod", "time", "table"):
                r = f.release([q], dirs); conflict["tried"].append(dict(q=q, chi2=r.get("chi2"), consistent=r.get("consistent"), significant=r.get("significant"), estimates=r.get("estimates")))
                if r.get("resolved"):
                    conflict["resolved_by"] = q; f.update_and_lock(dirs); break
            if conflict["resolved_by"] is None:
                conflict["unexplained"] = True; f.dirs = []; f.locked = True; f.ev("unexplained", dirs=dirs)
    return f.finish("fixed", conflict)
