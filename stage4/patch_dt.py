p='s4_runs.py'; s=open(p).read()
a='dt = min(0.4 * ds.dt_stable(R.E0, R.NU), S3V.S2V.contact_dt(ds, KA)[0], R.DT9); t0 = time.time()'
assert s.count(a)==1
s=s.replace(a,'dt = min(0.4 * ds.dt_stable(max(R.E0, E0c), R.NU), S3V.S2V.contact_dt(ds, KA)[0], R.DT9); t0 = time.time()      # stage 4: step from the stiffer of E0 (stage 2) and the law\'s initial modulus')
open(p,'w').write(s); print('ok')
