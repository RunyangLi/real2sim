"""patch 5: rod end with a rounded rim (fillet radius re): penetration and normal from the signed distance of the rounded cylinder, so the contact
normal turns continuously from the end face (-ax) to the side (radial) instead of switching where the two penetrations are equal (a 90 degree jump
in the force direction = a discontinuous step map). Rod friction blended from mu_s (end) to mu_sd (side) by -n.ax. re = 0 gives the previous law."""
def sub(fn, old, new, n=1):
    s = open(fn).read(); assert s.count(old) == n, (fn, old[:60], s.count(old)); open(fn, "w").write(s.replace(old, new))

sub("ad_sim.py", "vs: V3, mu_s: f64, mu_sd: f64, eps_v: f64,\n", "vs: V3, mu_s: f64, mu_sd: f64, eps_v: f64, re: f64,\n")
sub("ad_sim.py", """        if d < rad:
            pr = rad - d
            n = -ax
            pe = h
            mu_c = mu_s
            if pr < h:
                n = rv / d
                pe = pr
                mu_c = mu_sd
            an = k2 * pe""",
"""        if d < rad:
            qx = d - (rad - re)                                           # rounded cylinder: core radius rad - re, end plane at h = re, plus a ball of radius re
            qy = re - h
            rh = rv / d
            n = -ax
            pe = h
            if qx > f64(0.0) and qy > f64(0.0):                           # rim arc
                lq = wp.sqrt(qx * qx + qy * qy)
                n = (qx * rh - qy * ax) / lq
                pe = re - lq
            elif qx >= qy:                                                # side (pe = rad - d)
                n = rh
                pe = re - qx
            mu_c = mu_sd + (mu_s - mu_sd) * wp.max(-wp.dot(n, ax), f64(0.0))
            if pe < f64(0.0):
                pe = f64(0.0)
            an = k2 * pe""")
sub("ad_sim.py", 'f64(c.get("eps_v", 0.0))]', 'f64(c.get("eps_v", 0.0)), f64(c.get("re", 0.0))]')
sub("ad_real.py", "eps_v=float(opt.get('eps_v', 1e-3)), fps=fps,", "eps_v=float(opt.get('eps_v', 1e-3)), re=float(opt.get('re', 3e-3)), fps=fps,")
print("patch5 applied")
