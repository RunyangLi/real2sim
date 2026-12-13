p='s4_an.py'; s=open(p).read()
a='inv_ml_max=float(max(o["inv_ml"] for n in takes for o in R_[t][n])), madd_max=float(max(o["madd_max"] for n in takes for o in R_[t][n])), **m)'
assert s.count(a)==1
s=s.replace(a,'inv_ml_max=float(max(o["inv_ml"] for n in takes for o in R_[t][n])), madd_max=float(max(o["madd_max"] for n in takes for o in R_[t][n])), J_pokes=m["J"], **{k_: v_ for k_, v_ in m.items() if k_ != "J"})')
open(p,'w').write(s)
