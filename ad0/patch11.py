"""patch 11: joint fit warm-started from the two-stage material (warm=1, default; warm=0 starts from the start material as before);
resume=<tag> reuses the start pose, the point-cloud geometry, its lambda and the two-stage material of an earlier run (out/<tag>.npz/.json)
instead of recomputing them (the observations are regenerated with the same seeds); sfx=<s> is appended to the output tag."""
def sub(fn, old, new, n=1):
    s = open(fn).read(); assert s.count(old) == n, (fn, old[:60], s.count(old)); open(fn, "w").write(s.replace(old, new))

fn = "ad_real.py"
sub(fn, """    tag = f"{sc}_T{TAKE}"; f = open(""", """    tag = f"{sc}_T{TAKE}" + opt.get("sfx", ""); f = open(""")
sub(fn, """    if opt.get("pose", "1") == "1":
        say("rigid pose of the start shape""", """    prev = opt.get("resume")
    if prev:
        z = np.load(f"{OUT}/{prev}.npz"); Vstart = z["Vstart"]; mesh_s = dict(mesh, X0=Vstart); par = G.Param(Vstart, mesh["T"], mesh["tri"])
        say(f"resumed from {prev}: start pose, point-cloud geometry, lambda and two-stage material reused")
    elif opt.get("pose", "1") == "1":
        say("rigid pose of the start shape""")
L = open(fn).read().split("\n"); i = [k for k, l in enumerate(L) if l.startswith('    say("(0) point-cloud-only geometry')]; assert len(i) == 1; i = i[0]
assert L[i + 1].startswith('    res["lam"] = pc["lam"]') and L[i + 2].startswith('    say("(1) two-stage') and L[i + 3].startswith('    res["scores"].append(score("two-stage"')
L[i:i + 4] = ["    if prev:",
              '        a_pc = z["a_pc"]; th2 = z["th2"]; prob.lam = json.load(open(f"{OUT}/{prev}.json"))["lam"]; res["lam"] = prob.lam; res["resumed_from"] = prev',
              '        say(f"two-stage material reused: mu {100 * (np.exp(th2[0] - th_t[0]) - 1):+.2f} %, nu {th2[1]:.3f}; lambda {prob.lam:.0e}"); res["scores"].append(score("two-stage", th2, a_pc))',
              "    else:"] + ["    " + l for l in L[i:i + 4]]
open(fn, "w").write("\n".join(L))
sub(fn, """say("(2) joint: material + every surface node, adjoint gradient, whitened L-BFGS")""",
    """warm = opt.get("warm", "1") == "1"; say(f"(2) joint: material + every surface node, adjoint gradient, whitened L-BFGS; start material: {'two-stage result' if warm else 'start'}")""")
sub(fn, """thj, aj = prob.solve(th0, a_pc, rounds=rounds""", """thj, aj = prob.solve(th2 if warm else th0, a_pc, rounds=rounds""")
print("patch11 applied")
