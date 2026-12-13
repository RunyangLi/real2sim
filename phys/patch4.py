s = open('cmaes_dice.py').read()
n0 = len(s)
s = s.replace('''        g, nu, mu, tau = [float(v) for v in x]; a = self.a; i0, i1 = self.runs[p - 1]; tip = self.tk["tip"][i0 : i1 + 1]
''', '''        g, nu, mu, tau = [float(v) for v in x]; a = self.a; i0, i1 = self.runs[p - 1]
        low = np.flatnonzero(self.tk["tip"][i0 : i1 + 1, 2] < a.zmin)
        if len(low):
            i1 = i0 + int(low[0]) - 1                                       # keep the loading part down to the tip height zmin
        tip = self.tk["tip"][i0 : i1 + 1]
''')
s = s.replace('''    ap.add_argument("--probe", default=None,''', '''    ap.add_argument("--zmin", type=float, default=0.0, help="use each poke only until the stick tip first goes below this height [m]")
    ap.add_argument("--probe", default=None,''')
s = s.replace('''; fit on {pr.fit}, validate on {pr.val}; sigma_F {a.sigma_F} N, sigma_s {1e3*a.sigma_s} mm")''', '''; fit on {pr.fit}, validate on {pr.val}; sigma_F {a.sigma_F} N, sigma_s {1e3*a.sigma_s} mm"
          + (f"; each poke used until the tip is below {1e3*a.zmin:.0f} mm" if a.zmin > 0 else "; whole pokes (loading and unloading)"))
    print(f"numerics: substeps {a.substeps}, iterations {a.iters}, mass x{a.mass_scale:g}, E0 {a.E0/1e3:.1f} kPa, solver {a.solver}")''')
open('cmaes_dice.py', 'w').write(s); print('patched', n0, '->', len(s))
