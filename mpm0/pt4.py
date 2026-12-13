import hashlib
s = open('mpm_take.py').read()
assert hashlib.md5(s.encode()).hexdigest() == 'a5f1298a408a60a5b80e5f8c93aaf57c', 'not the first version'
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
rep("""    wall = time.time() - t1
    for j in js:""", """    wall = time.time() - t1
    if FAIL[0] < 0 and nf <= w1:
        FAIL[:] = nf  # truncated run (NRUN): later pokes are skipped by the archive readers
    for j in js:""")
rep("wall=wall, nsub=sim.nstep, cands=json.dumps(cl), failed=FAIL, **per)", "wall=wall, nsub=sim.nstep, cands=json.dumps(cl), failed=FAIL, truncated=(nf if nf <= w1 else -1), **per)")
open('mpm_take.py', 'w').write(s); print('patched', hashlib.md5(s.encode()).hexdigest())
