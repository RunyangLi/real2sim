"""patch 3: L-BFGS-B can stop at the evaluation cap on a line-search trial point (higher L than its start); keep and return the best point evaluated."""
def sub(fn, old, new):
    s = open(fn).read(); assert s.count(old) == 1, (fn, old[:60], s.count(old)); open(fn, "w").write(s.replace(old, new))

sub("ad_problem.py", """                hist.append(dict(L=o["L"], LF=o["LF"], Lpc=o["Lpc"], Lreg=o["Lreg"], frms=o["frms"], theta=th.tolist())); return o["L"], g
            y0 = self.pack(theta, a); L0 = fun(y0)[0]
            res = minimize(fun, y0, jac=True, method="L-BFGS-B", bounds=[(None, None), (0.0, 3.5)] + [(None, None)] * self.par.ns, options=dict(maxiter=iters, maxfun=iters + 8))
            theta, a = self.unpack(res.x); h = hist[-1] if hist else {}""",
"""                hist.append(dict(L=o["L"], LF=o["LF"], Lpc=o["Lpc"], Lreg=o["Lreg"], frms=o["frms"], theta=th.tolist(), y=np.array(y))); return o["L"], g
            y0 = self.pack(theta, a); L0 = fun(y0)[0]
            res = minimize(fun, y0, jac=True, method="L-BFGS-B", bounds=[(None, None), (0.0, 3.5)] + [(None, None)] * self.par.ns, options=dict(maxiter=iters, maxfun=iters + 8))
            yb = min(hist, key=lambda q: q["L"]); theta, a = self.unpack(yb["y"]); res.fun = min(float(res.fun), yb["L"])     # best point evaluated
            for q in hist:
                q.pop("y", None)""")

sub("ad_problem.py", """        th = np.array([y[0] * 0.2, y[1] * 0.1]); o = prob.evaluate(th, a); hist.append(dict(L=o["L"], frms=o["frms"], theta=th.tolist()))
        return o["L"], np.array([o["gtheta"][0] * 0.2, o["gtheta"][1] * 0.1])
    res = minimize(fun, [theta0[0] / 0.2, theta0[1] / 0.1], jac=True, method="L-BFGS-B", bounds=[(None, None), (0.0, 3.5)], options=dict(maxiter=iters, maxfun=iters + 10))
    th = np.array([res.x[0] * 0.2, res.x[1] * 0.1]); say""",
"""        th = np.array([y[0] * 0.2, y[1] * 0.1]); o = prob.evaluate(th, a); hist.append(dict(L=o["L"], frms=o["frms"], theta=th.tolist()))
        return o["L"], np.array([o["gtheta"][0] * 0.2, o["gtheta"][1] * 0.1])
    res = minimize(fun, [theta0[0] / 0.2, theta0[1] / 0.1], jac=True, method="L-BFGS-B", bounds=[(None, None), (0.0, 3.5)], options=dict(maxiter=iters, maxfun=iters + 10))
    hb = min(hist, key=lambda q: q["L"]); th = np.array(hb["theta"]); res.fun = min(float(res.fun), hb["L"]); say""")
print("patch3 applied")
