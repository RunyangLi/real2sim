import hashlib
s = open('mpm_an.py').read()
assert hashlib.md5(s.encode()).hexdigest() == '3324b5ce97b4a834fbba43c9a7291041', 'not the first version'
a = """prony_J=W - Wr, hysteresis_J=Wr - dEl, viscoelastic_plus_prony_J=W - dEl, closure_J="""
b = """maxwell_J=W - (1.0 - g1) * Wr, hysteresis_J=(1.0 - g1) * (Wr - dEl), stored_elastic_J=(1.0 - g1) * dEl, stress_work_J=W, viscoelastic_plus_prony_J=W - (1.0 - g1) * dEl, closure_J="""
assert s.count(a) == 1; s = s.replace(a, b)
a2 = """            dKE = q["ke"][e1] - q["ke"][b]; dPE"""
b2 = """            g1 = float(json.loads(str(Z["case"]))["g1"]); dKE = q["ke"][e1] - q["ke"][b]; dPE"""
assert s.count(a2) == 1; s = s.replace(a2, b2)
open('mpm_an.py', 'w').write(s); print('patched', hashlib.md5(s.encode()).hexdigest())
