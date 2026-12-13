"""patch13: in evaluate_cv keep the validation pokes in the force time line of the all-drop fit, so the test poke carries their
relaxation history (the 0.3 s term reaches across the 0.2 s gap between pokes 3 and 4)."""
import hashlib
p = open("physid.py").read()
a = 'out = Problem.evaluate(self, spec, fit=fit, sets={"train": fit, "test": test})'
assert p.count(a) == 1
p = p.replace(a, 'out = Problem.evaluate(self, spec, fit=fit, sets={"train": fit, "valp": val, "test": test})   # val pokes stay in the time line')
open("physid.py", "w").write(p)
print("physid.py", hashlib.md5(open("physid.py", "rb").read()).hexdigest())
