"""patch 6: 'near the fitted pokes' mask from the rod tip at the frame of peak observed force (not the last frame of the window, where the rod
may be withdrawn), in the body frame of the actual placement (x = R X + tp)."""
def sub(fn, old, new, n=1):
    s = open(fn).read(); assert s.count(old) == n, (fn, old[:60], s.count(old)); open(fn, "w").write(s.replace(old, new))

sub("ad_real.py", """Rb = np.asarray(setup["R"]); tb = np.asarray(cfg["t0"])""", """Rb = np.asarray(setup["R"]); tb = np.asarray(cfg["tp"])""")
sub("ad_real.py", """        cb = (pokes[i]["tips"][-1] - tb) @ Rb; near |= np.linalg.norm(Xs0 - cb, axis=1) < 0.025""",
"""        kpk = int(np.argmax(obs["F"][i])); cb = (pokes[i]["tips"][kpk] - tb) @ Rb; near |= np.linalg.norm(Xs0 - cb, axis=1) < 0.025""")
sub("ad_real.py", """    say(f"scenario {sc}, take {TAKE}:""", """    say(f"options {opt}"); say(f"scenario {sc}, take {TAKE}:""")
print("patch6 applied")
