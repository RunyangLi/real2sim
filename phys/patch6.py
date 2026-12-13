s = open('poke_sim.py').read()
n0 = len(s)
s = s.replace('keep=None, rod_shape="sphere", rod_length=0.19, verbose=False):', 'keep=None, rod_shape="sphere", rod_length=0.19, verbose=False, tet_scale=None):')
s = s.replace('''    for i in np.where(fixed)[0]:
        b.particle_mass[int(i)] = 0.0
''', '''    for i in np.where(fixed)[0]:
        b.particle_mass[int(i)] = 0.0
    if tet_scale is not None:                                       # per-tet stiffness multiplier (e.g. a stiffer skin)
        tet_scale = np.asarray(tet_scale, float); assert len(b.tet_materials) == len(T)
        b.tet_materials = [(m[0] * c, m[1] * c, m[2]) for m, c in zip(b.tet_materials, tet_scale)]
        mu, lam = mu * tet_scale, lam * tet_scale
''')
s = s.replace('''        P = mu * F + (lam_nh * (J - alpha))[:, None, None] * cof''', '''        P = np.reshape(mu, (-1, 1, 1)) * F + (lam_nh * (J - alpha))[:, None, None] * cof''')
open('poke_sim.py', 'w').write(s); print('patched', n0, '->', len(s))
