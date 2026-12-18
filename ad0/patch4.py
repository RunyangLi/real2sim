"""patch 4: friction regularised with a velocity scale eps_v (viscous below eps_v, Coulomb above): dv_t = -v_t cap / sqrt(s^2 + cap^2 + eps_v^2).
eps_v = 0 reproduces the previous law (regularisation width cap = mu a_n dt, ~2e-5 m/s: stick-slip kinks make the objective rough)."""
def sub(fn, old, new, n=1):
    s = open(fn).read(); assert s.count(old) == n, (fn, old[:60], s.count(old)); open(fn, "w").write(s.replace(old, new))

sub("ad_sim.py", "vs: V3, mu_s: f64, mu_sd: f64,\n", "vs: V3, mu_s: f64, mu_sd: f64, eps_v: f64,\n")
sub("ad_sim.py", "vn = vn - vt * (cap / wp.sqrt(s * s + cap * cap))", "vn = vn - vt * (cap / wp.sqrt(s * s + cap * cap + eps_v * eps_v))")
sub("ad_sim.py", "dv = dv - vt * (cap / wp.sqrt(s * s + cap * cap))", "dv = dv - vt * (cap / wp.sqrt(s * s + cap * cap + eps_v * eps_v))")
sub("ad_sim.py", 'f64(c["mu_s"]), f64(c["mu_sd"])]', 'f64(c["mu_s"]), f64(c["mu_sd"]), f64(c.get("eps_v", 0.0))]')
sub("ad_real.py", "mu_s=0.5, mu_sd=0.0, fps=fps,", "mu_s=0.5, mu_sd=0.0, eps_v=float(opt.get('eps_v', 1e-3)), fps=fps,")
print("patch4 applied")
