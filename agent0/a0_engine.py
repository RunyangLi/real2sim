"""agent0 engine: one state machine, one set of tools and judgments for both flows. States: geometry -> locked/physics -> attributed -> done.
Every action goes through act(): guard (is the action allowed in this state, within budget), tool, judgment by code, ledger entry.
The engine never opens scenarios/secret; the hold-out take is evaluated only in finish() and its numbers are not put into summaries."""
import os, sys, json, time, copy, numpy as np
from a0_common import *
import a0_geom as G, a0_obs as O, a0_phys as PH

GOBS = ("G1", "G2", "G3", "G4", "G5", "G6"); REGIONS = ("top", "bottom", "sides", "all")
ACTIONS = dict(geometry=("set_level", "include", "remove", "set_reg", "fit_geometry", "request_lock"),
               physics=("free", "fix", "fit_physics", "run_attribution", "finish"),
               attributed=("propose_geometry_hypothesis", "release_alignment", "declare_unidentifiable", "free", "fix", "fit_physics", "run_attribution", "finish"))
TH = dict(adm_mean=0.0002, adm_rms=0.5 * SIG_S, adm_onset=0.0003, esc_frac=0.05, lock_within=0.95, lock_std=0.0005, lock_std_frac=0.90, lock_onset=0.0005, lock_gap=0.0003,
          free_se=0.20, unlock_share=0.20, unlock_z=2.0, confirm_rms=0.00005, confirm_std=2.0, align_share=0.20)


DEFAULT_OBS = ("G1", "G3", "G4", "G6")          # included by default (prompt P2 step 1); G2 and G5 only after R1 admission


class Engine:
    def __init__(self, sc, level="L1", tag=None, budget=10 ** 9, fit_geometry=True, log=print):
        self.scn = O.load_scene(sc, level); self.pub = self.scn["pub"]; self.tag = tag or f"{sc}_{level}"; self.out = f"{A0}/out/{self.tag}"; os.makedirs(self.out, exist_ok=True)
        self.cnt = Counter(); self.budget = budget; self.log = log; self.state = "geometry"; self.step = 0; self.ledger = open(self.out + "/ledger.jsonl", "a")
        self.shape = G.Shape(self.scn["V_init"], self.scn["T"], self.scn["tri"], level=1); self.gobs = set(); self.adm = None; self.geo = None; self.locked = False; self.lock_forced = False
        self.w_onset = 1.0; self.lab, self.parea = G.make_patches(self.scn["V_init"], self.scn["tri"], 100); self.phys = None; self.attr = None; self.metrics = {}; self.released = []; self.unident = []
        self.geom_changes = []; self.fit_takes = list(self.pub["takes_fit"]); self.do_geometry = fit_geometry; self.t0 = time.time(); self.boot = None; self.hyp_used = False
        R0 = np.array(self.pub["start_pose"][str(self.fit_takes[0])]["R"]); az = int(np.argmax(np.abs(R0[2]))); self.vert = (az, 1 if R0[2, az] > 0 else -1)

    # ------------------------------------------------------------------ ledger and guard
    def record(self, **kw):
        kw.update(step=self.step, t=round(time.time() - self.t0, 1), forwards=self.cnt.n); self.ledger.write(json.dumps(kw, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)) + "\n"); self.ledger.flush()

    def allowed(self):
        return ACTIONS.get(self.state, ())

    def act(self, action, params=None, who="fixed"):
        """-> dict(ok, reason, result). Guards and judgments are code; a rejected action changes nothing."""
        params = params or {}; self.step += 1; before = dict(self.metrics); st = self.state
        if action not in self.allowed():
            res = dict(ok=False, reason=f"action '{action}' is not allowed in state '{st}'", result=None)
        else:
            try:
                res = getattr(self, "a_" + action)(**params)
            except TypeError as e:
                res = dict(ok=False, reason=f"bad parameters: {e}", result=None)
        self.record(who=who, state=st, action=action, params=params, ok=res["ok"], reason=res.get("reason"), result=res.get("result"), state_after=self.state)
        self.log(f"[{self.tag}] step {self.step} {st}: {action} {json.dumps(params, ensure_ascii=False)} -> {'ok' if res['ok'] else 'REJECTED: ' + str(res.get('reason'))}")
        res["before"] = before; return res

    def need(self, n):
        return self.cnt.n + n <= self.budget

    # ------------------------------------------------------------------ R1 admission
    def admission(self):
        if self.adm is not None:
            return self.adm
        n = self.fit_takes[0]; tk = self.scn["takes"][n]; m0 = dict(self.pub["mat_init"]); sp = self.pub["start_pose"][str(n)]; V = self.scn["V_init"]; var = [m0]
        for k, vals in (("hmu", (0.7 * m0["hmu"], 1.3 * m0["hmu"])), ("hh", (0.4, 0.8)), ("g1", (0.2, 0.6))):
            var += [dict(m0, **{k: v}) for v in vals]
        Z = run_forwards([make_job(n, V, m, sp["R"], sp["t"], tk["traj"], zf=self.pub["z_floor"]) for m in var], f"{self.tag}:admission", self.cnt)
        tri = self.scn["tri"]; surf = np.unique(tri); loc = -np.ones(tri.max() + 1, int); loc[surf] = np.arange(len(surf)); tl = loc[tri]; free = [k for k in range(1, tk["nf"]) if tk["free"][k]]; dfm = [k for k in range(1, tk["nf"]) if not tk["free"][k]]
        Xb = Z[0]["Xs"].astype(float); ob = O.onsets(dict(tk, F=Z[0]["F"])); rows = []

        def vnorm(X):
            n_ = np.cross(X[tl[:, 1]] - X[tl[:, 0]], X[tl[:, 2]] - X[tl[:, 0]]); N = np.zeros_like(X)
            for a in range(3):
                np.add.at(N, tl[:, a], n_)
            return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)
        def kab(A, B):
            """rigid (R, t) with A @ R.T + t ~ B: the geometry fit has a free pose per frame, so the admission compares shapes after removing it"""
            ca, cb = A.mean(0), B.mean(0); U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb)); D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R_ = Vt.T @ D @ U.T; return R_, cb - ca @ R_.T
        for i in range(1, 7):
            Xp = Z[i]["Xs"].astype(float); d1 = []; d2 = []; T_ = {}
            for k in free:
                R_, t_ = kab(Xp[k], Xb[k]); T_[k] = (R_, t_); d1.append((((Xp[k] @ R_.T + t_) - Xb[k]) * vnorm(Xb[k])).sum(1))
            d1 = np.concatenate(d1)
            for k in dfm:
                far = np.linalg.norm(Xb[k] - tk["tips"][k], axis=1) > 0.080; R_, t_ = kab(Xp[k][far], Xb[k][far]); T_[k] = (R_, t_); d2.append((((Xp[k] @ R_.T + t_) - Xb[k]) * vnorm(Xb[k])).sum(1)[far])
            d2 = np.concatenate(d2); d4 = np.array([Xp[k][:, 2].min() - Xb[k][:, 2].min() for k in free]); op = O.onsets(dict(tk, F=Z[i]["F"]))
            tk_ = lambda k: T_[min(T_, key=lambda q: abs(q - k))]
            do = max([float(np.linalg.norm(a["p"] @ tk_(a["k"])[0].T + tk_(a["k"])[1] - b["p"])) for a, b in zip(op, ob)] or [np.inf]) if len(op) == len(ob) else np.inf
            rows.append(dict(case=i, G1=(float(d1.mean()), float(np.sqrt((d1 ** 2).mean()))), G2=(float(d2.mean()), float(np.sqrt((d2 ** 2).mean()))), G4=(float(d4.mean()), float(np.sqrt((d4 ** 2).mean()))), onset=do))
        ok = {g: bool(all(abs(r[g][0]) <= TH["adm_mean"] and r[g][1] <= TH["adm_rms"] for r in rows)) for g in ("G1", "G2", "G4")}
        ok["G3"] = ok["G5"] = bool(all(r["onset"] <= TH["adm_onset"] for r in rows)); ok["G6"] = True
        worst = {g: dict(max_abs_mean_mm=1e3 * max(abs(r[g][0]) for r in rows), max_rms_mm=1e3 * max(r[g][1] for r in rows)) for g in ("G1", "G2", "G4")}; worst["G3"] = worst["G5"] = dict(max_shift_mm=1e3 * max(r["onset"] for r in rows))
        self.adm = dict(admitted=ok, worst=worst, rows=rows, cases=["sigma_p x0.7", "sigma_p x1.3", "H=0.4", "H=0.8", "g1=0.2", "g1=0.6"]); jdump(self.adm, self.out + "/admission.json"); return self.adm

    # ------------------------------------------------------------------ geometry actions
    def a_set_level(self, level):
        if level not in (1, 2):
            return dict(ok=False, reason="level must be 1 or 2")
        g = self.shape.get(); self.shape.level = int(level); self.shape.set(np.r_[g, np.zeros(max(0, self.shape.npar() - len(g)))]); return dict(ok=True, result=dict(level=level))

    def a_include(self, obs):
        if obs not in GOBS:
            return dict(ok=False, reason=f"unknown observable {obs}")
        if not self.need(0 if self.adm is not None else 7):
            return dict(ok=False, reason="forward budget exhausted")
        adm = self.admission(); w = adm["worst"].get(obs, {})
        if not adm["admitted"][obs] and obs not in DEFAULT_OBS:
            return dict(ok=False, reason=f"R1 admission failed for {obs}: {w}", result=w)
        self.gobs.add(obs); return dict(ok=True, result=dict(admitted=bool(adm["admitted"][obs]), default_observable=obs in DEFAULT_OBS, **w))

    def a_remove(self, obs):
        self.gobs.discard(obs); return dict(ok=True, result=dict(included=sorted(self.gobs)))

    def _region(self, region):
        ax, sg = self.vert; lay = self.shape.cp[:, ax]; top = 3 if sg > 0 else 0
        return dict(top=lay == top, bottom=lay == 3 - top, sides=(lay != top) & (lay != 3 - top), all=np.ones(64, bool))[region]

    def a_set_reg(self, region, strength):
        if region not in REGIONS or not (0.01 <= float(strength) <= 100.0):
            return dict(ok=False, reason="region must be one of top/bottom/sides/all and strength within 0.01..100")
        self.shape.regw[self._region(region)] = float(strength); return dict(ok=True, result=dict(region=region, strength=float(strength)))

    def _frames(self):
        fit, held, ons, fre = [], [], [], []
        for n in self.fit_takes:
            tk = self.scn["takes"][n]; sp = self.pub["start_pose"][str(n)]; R0, t0 = np.array(sp["R"]), np.array(sp["t"]); idx = [k for k in range(tk["nf"]) if tk["free"][k]]; mine = []
            for j, k in enumerate(idx):
                rec = dict(P=tk["pts"][k], R=R0.copy(), t=t0.copy(), take=n, k=k, fit=True, kind="G1")
                if j % 3 == 2:
                    held.append(rec)
                elif "G1" in self.gobs:
                    mine.append(len(fit)); fit.append(rec)
            if "G2" in self.gobs:
                for k in [k for k in range(tk["nf"]) if not tk["free"][k]][::2]:
                    P = tk["pts"][k]; P = P[np.linalg.norm(P - tk["tips"][k], axis=1) > 0.080]; mine.append(len(fit)); fit.append(dict(P=P, R=R0.copy(), t=t0.copy(), take=n, k=k, fit=True, kind="G2"))
            near = lambda k: mine[int(np.argmin([abs(fit[i]["k"] - k) for i in mine]))] if mine else None
            for o in tk["onsets"]:
                if mine:
                    ons.append(dict(p=o["p"], f=near(o["k"]), take=n, poke=o["poke"]))
                    if "G5" in self.gobs:
                        i0 = tk["runs"][o["poke"]][0]; fre += [dict(p=tk["tips"][k], f=near(k)) for k in range(i0, o["k"] + 1) if abs(tk["F"][k, 2]) < 1.0]
        return fit, held, ons, fre

    def _geo_report(self, fit, held, ons):
        sh = self.shape; ps = G.patch_stats(sh, held, self.lab, self.parea, SIG_S, self.pub["z_floor"], "G4" in self.gobs); surf = G.Surf(sh.nodes(), sh.tri)
        d = np.array([surf.closest(((o["p"] - fit[o["f"]]["t"]) @ fit[o["f"]]["R"])[None])[0][0] for o in ons]) if ons else np.zeros(0)
        gap = max([abs(float((sh.nodes() @ f["R"].T + f["t"])[:, 2].min() - self.pub["z_floor"])) for f in fit] or [0.0]); bs = G.bootstrap(sh) if hasattr(sh, "_lin") else None; self.boot = bs
        obs_nodes = np.unique(sh.tri[ps["observed"][self.lab]]); stdn = bs["node_std"][obs_nodes] if bs else np.zeros(1)
        rep = dict(level=sh.level, included=sorted(self.gobs), frames_fit=len(fit), frames_heldout=len(held), heldout_rms_mm=1e3 * ps["rms"], heldout_mean_mm=1e3 * ps["mean_all"], frac_within=ps["frac_within"], frac_over=ps["frac_over"],
                   observed_area_frac=ps["observed_area_frac"], node_std_frac_ok=float((stdn <= TH["lock_std"]).mean()), node_std_p90_mm=1e3 * float(np.percentile(stdn, 90)), onset_n=len(d),
                   onset_common_mm=1e3 * float(d.mean()) if len(d) else 0.0, onset_rms_mm=1e3 * float(np.sqrt(((d - d.mean()) ** 2).mean())) if len(d) else 0.0, support_gap_mm=1e3 * gap, inverted=sh.inverted(),
                   scales=np.exp(sh.ls).tolist(), density=MASS / float(G.tetvol(sh.nodes(), sh.T).sum()), mode_std_mm=[1e3 * float(np.sqrt((m ** 2).sum(1).mean())) for m in bs["modes"]] if bs else [])
        rep["escalate"] = bool(sh.level == 1 and rep["frac_over"] >= TH["esc_frac"])
        rep["lock"] = dict(c1=bool(rep["frac_within"] >= TH["lock_within"]), c2=bool(rep["node_std_frac_ok"] >= TH["lock_std_frac"]), c3=bool(rep["onset_rms_mm"] <= 1e3 * TH["lock_onset"]), c4=bool(rep["support_gap_mm"] <= 1e3 * TH["lock_gap"]), c5=bool(rep["inverted"] == 0))
        rep["lock_pass"] = bool(all(rep["lock"].values())); return rep

    def a_fit_geometry(self):
        fit, held, ons, fre = self._frames()
        if not fit:
            return dict(ok=False, reason="no surface observable (G1 or G2) is included")
        rep0 = G.fit_geometry(self.shape, fit, SIG_S, self.pub["z_floor"], onsets=ons if "G3" in self.gobs else (), use_support="G4" in self.gobs, w_onset=self.w_onset, free=fre, log=self.log)
        self.geo = self._geo_report(fit, held, ons); self.geo.update(fit_iters=rep0["iters"]); self._fitframes = fit; self.metrics.update({f"geom.{k}": v for k, v in self.geo.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        np.save(self.out + f"/shape_step{self.step}.npy", self.shape.nodes()); return dict(ok=True, result={k: v for k, v in self.geo.items()})

    def a_request_lock(self, force=False):
        if self.geo is None:
            if not self.do_geometry:                                                       # control: the start mesh as it is, poses only
                self.locked = True; self.lock_forced = True; self._enter_physics(); return dict(ok=True, result=dict(locked=True, note="geometry not fitted (control)"))
            return dict(ok=False, reason="fit the geometry first")
        if not self.geo["lock_pass"] and not force:
            return dict(ok=False, reason=f"R2 lock criteria not met: {self.geo['lock']}", result=self.geo["lock"])
        self.locked = True; self.lock_forced = not self.geo["lock_pass"]; self._enter_physics(); return dict(ok=True, result=dict(locked=True, forced=self.lock_forced, criteria=self.geo["lock"]))

    # ------------------------------------------------------------------ physics
    def _enter_physics(self):
        V = self.shape.nodes(); surf = G.Surf(V, self.shape.tri); poses = {}
        for n in self.fit_takes + [self.pub["take_holdout"]]:
            tk = self.scn["takes"][n]; sp = self.pub["start_pose"][str(n)]; R, t, _ = G.fit_pose(surf, tk["pts"][0], np.array(sp["R"]), np.array(sp["t"]), SIG_S, self.pub["z_floor"], 0.00003, iters=10); poses[n] = (R, t)
        old = self.phys; self.phys = PH.Phys(self.scn, V, poses, old.mat if old else self.pub["mat_init"], self.cnt, self.tag)
        if old:
            self.phys.mat0 = old.mat0; self.phys.align = dict(old.align); self.phys.free = list(old.free); self.phys.afree = list(old.afree)
        self.state = "physics"; self.attr = None; self.ident = None; np.save(self.out + "/shape_locked.npy", V); jdump({n: dict(R=p[0], t=p[1]) for n, p in poses.items()}, self.out + "/poses.json")

    def _ident(self):
        if self.ident is None:
            b = self.phys.base(); self.ident = self.phys.sensitivities(); self.metrics.update({"phys.cost": b["cost"], "phys.force_rms_N": b["force_rms_N"], "phys.surf_rms_mm": b["surf_rms_mm"]}); jdump(self.ident, self.out + f"/ident_step{self.step}.json")
        return self.ident

    def a_free(self, param):
        if param not in PH.CAND:
            return dict(ok=False, reason=f"unknown parameter {param}; candidates: {PH.CAND}")
        if self.ident is None and not self.need(2 * len(self.fit_takes) * 5 + len(self.fit_takes)):
            return dict(ok=False, reason="forward budget exhausted")
        row = self._ident()["table"][param]
        if not row["can_free"]:
            return dict(ok=False, reason=f"R3: not identifiable (se {row['se_with_freer']:.3f}, max |cos| {row['max_cos_with_freer']:.3f})", result=row)
        if param not in self.phys.free:
            self.phys.free.append(param)
        return dict(ok=True, result=dict(free=list(self.phys.free), **row))

    def a_fix(self, param):
        if param in self.phys.free:
            self.phys.free.remove(param)
        return dict(ok=True, result=dict(free=list(self.phys.free)))

    def a_fit_physics(self):
        nt = len(self.fit_takes)
        if self.ident is None and not self.need(11 * nt):
            return dict(ok=False, reason="forward budget exhausted")
        self._ident(); room = min(40, self.budget - self.cnt.n)
        if room < nt:
            return dict(ok=False, reason="forward budget exhausted")
        if not self.phys.free and not self.phys.afree:
            return dict(ok=False, reason="no free parameter")
        res = self.phys.fit(room, self.log); self.metrics.update({"phys.cost": res["cost"], "phys.force_rms_N": res["force_rms_N"], "phys.surf_rms_mm": res["surf_rms_mm"]}); self.metrics.update({f"mat.{p}": v for p, v in res["mat"].items()})
        self.metrics.update({f"align.{a}": v for a, v in res["align"].items()}); self.attr = None; self.state = "physics"; self.fitres = res; return dict(ok=True, result=res)

    def a_run_attribution(self):
        nt = len(self.fit_takes); nm = len(self.boot["modes"]) if self.boot else 0; cost = (0 if self.ident is not None else 11 * nt) + (0 if hasattr(self.phys, "Jg") or not nm else 2 * nm * nt) + (0 if hasattr(self.phys, "Ja") else 4 * nt)
        if not self.need(cost):
            return dict(ok=False, reason=f"forward budget exhausted (attribution needs {cost})")
        self._ident()
        if nm and not hasattr(self.phys, "Jg"):
            self.phys.geometry_jac(self.boot["modes"])
        if not hasattr(self.phys, "Ja"):
            self.phys.alignment_jac()
        a = self.phys.attribution(); self.attr = a; self.state = "attributed"; self.metrics.update({"attr.share_material": a["share_material"], "attr.share_geometry": a["share_geometry"], "attr.share_neither": a["share_neither"]})
        self.metrics.update({f"attr.z{k}": z for k, z in enumerate(a["z"])}); self.metrics.update({f"attr.share_{k}": v["share"] for k, v in a["alignment"].items()}); jdump(a, self.out + f"/attribution_step{self.step}.json"); return dict(ok=True, result=a)

    def a_propose_geometry_hypothesis(self, direction, region="top", confirm="G1"):
        a = self.attr; k = int(direction)
        if self.hyp_used:
            return dict(ok=False, reason="one follow-up round only")
        if not a["z"] or k >= len(a["z"]) or region not in REGIONS or confirm not in self.gobs:
            return dict(ok=False, reason="direction must index a geometric principal direction, region one of top/bottom/sides/all, confirm an included admitted observable")
        if not (a["share_geometry"] >= TH["unlock_share"] and a["z"][k] >= TH["unlock_z"]):
            return dict(ok=False, reason=f"R4 unlock not met: geometry-only share {a['share_geometry']:.3f} (need >= 0.20), z {a['z'][k]:.2f} (need >= 2)")
        self.hyp_used = True; keep = (self.shape.get().copy(), self.shape.regw.copy(), self.w_onset, copy.deepcopy(self.geo), self.boot); V0 = self.shape.nodes(); mode = self.boot["modes"][k]
        self.shape.regw[self._region(region)] *= 0.1; self.w_onset *= 10.0; fit, held, ons, fre = self._frames()
        G.fit_geometry(self.shape, fit, SIG_S, self.pub["z_floor"], onsets=ons if "G3" in self.gobs else (), use_support="G4" in self.gobs, w_onset=self.w_onset, free=fre, log=self.log); new = self._geo_report(fit, held, ons)
        dV = self.shape.nodes() - V0; sv = np.unique(self.shape.tri); c = float((dV[sv] * mode[sv]).sum() / (mode[sv] ** 2).sum()); drms = new["heldout_rms_mm"] - keep[3]["heldout_rms_mm"]
        ok = bool(drms <= 1e3 * TH["confirm_rms"] and abs(c) >= TH["confirm_std"] and new["inverted"] == 0); res = dict(confirmed=ok, heldout_rms_change_mm=drms, change_in_std=c, surface_change_rms_mm=1e3 * float(np.sqrt((dV[sv] ** 2).sum(1).mean())))
        if ok:
            self.geo = new; self.geom_changes.append(res); self._enter_physics()
        else:
            self.shape.set(keep[0]); self.shape.regw = keep[1]; self.w_onset = keep[2]; self.geo = keep[3]; self.boot = keep[4]
        return dict(ok=True, result=res)

    def a_release_alignment(self, name):
        a = self.attr["alignment"]
        if name not in a:
            return dict(ok=False, reason=f"alignment must be one of {list(a)}")
        best = max(a, key=lambda k: a[k]["share"])
        if not (a[name]["share"] >= TH["align_share"] and name == best):
            return dict(ok=False, reason=f"share {a[name]['share']:.3f} (need >= 0.20 and the largest; largest is {best} {a[best]['share']:.3f})")
        if name not in self.phys.afree:
            self.phys.afree.append(name); self.released.append(name)
        self.state = "physics"; return dict(ok=True, result=dict(released=list(self.phys.afree), implied=a[name]["implied"]))

    def a_declare_unidentifiable(self, param):
        self.unident.append(param); self.a_fix(param) if param in PH.CAND else None; return dict(ok=True, result=dict(unidentifiable=list(self.unident)))

    def a_finish(self):
        self.finish(); return dict(ok=True, result=dict(done=True))

    # ------------------------------------------------------------------ end
    def finish(self):
        if self.phys is None:
            self.locked = True; self.lock_forced = True; self._enter_physics()
        ph = self.phys; prop = ph.propagate() if getattr(ph, "fitinfo", None) else {}; hold = ph.holdout()
        res = dict(tag=self.tag, scenario=self.scn["sc"], level=self.scn["level"], shape=self.out + "/shape_final.npy", poses={n: dict(R=p[0], t=p[1]) for n, p in ph.poses.items()}, mat={p: float(ph.mat[p]) for p in PH.CAND},
                   mat_init={p: float(self.pub["mat_init"][p]) for p in PH.CAND}, free=list(ph.free), intervals=prop, align=dict(ph.align), released=list(self.released), unidentifiable=list(self.unident), geometry=self.geo,
                   locked=self.locked, lock_forced=self.lock_forced, geom_changes=self.geom_changes, attribution=self.attr, admission=None if self.adm is None else self.adm["admitted"], ident=self.ident,
                   fit=getattr(self, "fitres", None), holdout=hold, forwards=self.cnt.n, forwards_cached=self.cnt.cached, gpu_s=self.cnt.gpu_s, wall_s=time.time() - self.t0, steps=self.step)
        np.save(self.out + "/shape_final.npy", ph.V); jdump(res, self.out + "/result.json"); self.state = "done"; self.result = res; return res

    # ------------------------------------------------------------------ summary for the policy (no truth, no hold-out numbers)
    def summary(self):
        s = dict(state=self.state, allowed_actions=list(self.allowed()), forwards_used=self.cnt.n, forwards_budget=self.budget, geometry=dict(level=self.shape.level, included=sorted(self.gobs), locked=self.locked, report=self.geo,
                 admission=None if self.adm is None else dict(admitted=self.adm["admitted"], worst=self.adm["worst"])))
        if self.phys is not None:
            s["physics"] = dict(material={p: float(self.phys.mat[p]) for p in PH.CAND}, material_prior={p: float(self.pub["mat_init"][p]) for p in PH.CAND}, free=list(self.phys.free), alignment=dict(self.phys.align), alignment_free=list(self.phys.afree),
                                identifiability=None if self.ident is None else self.ident["table"], last_fit=getattr(self, "fitres", None))
        if self.attr is not None:
            s["attribution"] = self.attr
        return s


def run_fixed(eng):
    """P2: the fixed order of rules.md section 6."""
    A = lambda a, **p: eng.act(a, p, "fixed")
    if eng.do_geometry:
        A("set_level", level=1)
        for g in ("G1", "G3", "G4", "G6", "G2", "G5"):
            A("include", obs=g)
        r = A("fit_geometry")
        if r["ok"] and r["result"]["escalate"]:
            A("set_level", level=2); A("fit_geometry")
        if not A("request_lock")["ok"]:
            A("request_lock", force=True)
    else:
        A("request_lock", force=True)
    for p in PH.CAND:
        A("free", param=p)
    A("fit_physics"); a = A("run_attribution").get("result")
    if a is None:
        A("finish"); return eng.result
    if a["z"] and a["share_geometry"] >= TH["unlock_share"] and max(a["z"]) >= TH["unlock_z"] and eng.do_geometry:
        r = A("propose_geometry_hypothesis", direction=int(np.argmax(a["z"])), region="top", confirm="G1")
        if r["ok"] and r["result"]["confirmed"]:
            for p in PH.CAND:
                A("free", param=p)
            A("fit_physics"); A("run_attribution")
    else:
        al = a["alignment"]; best = max(("rod", "time", "table"), key=lambda k: al[k]["share"])
        if al[best]["share"] >= TH["align_share"]:
            A("release_alignment", name=best); A("fit_physics"); A("run_attribution")
    A("finish"); return eng.result


if __name__ == "__main__":
    sc, level, mode = sys.argv[1], sys.argv[2], sys.argv[3]; pidlog(os.getpid(), f"a0_engine {sc} {level} {mode}")
    eng = Engine(sc, level, tag=f"{sc}_{level}_{mode}", fit_geometry=(mode != "control")); res = run_fixed(eng); print(json.dumps({k: res[k] for k in ("mat", "free", "align", "released", "forwards", "gpu_s", "holdout")}, default=float))
