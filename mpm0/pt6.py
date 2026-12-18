import hashlib
s = open('mpm_take.py').read()
assert hashlib.md5(s.encode()).hexdigest() == '061d72d2d433d733f1a2bf93f2553329', 'not the second version'
a = "sim.zf = st[\"zf\"]; sim.kdrag = st[\"k\"]; sim.set_state(v=vel, C=Cm); nf ="
b = "sim.zf = st[\"zf\"]; sim.kdrag = st[\"k\"]; sim.set_state(v=vel, C=Cm); sim.org_last = sim.org_np; nf ="
assert s.count(a) == 1; s = s.replace(a, b); open('mpm_take.py', 'w').write(s); print('patched', hashlib.md5(s.encode()).hexdigest())
