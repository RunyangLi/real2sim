s = open('mpm_view.py').read()
n0 = len(s)
s = s.replace('''fig, axs = plt.subplots(''', '''sv = dict(Fs=r["force"], Fm=Fm, tip=tip, snap=np.array(snap), x=np.array([g, nu, mu, tau]))
fig, axs = plt.subplots(''')
s = s.replace('''    x0 = 1e3 * tip[k, 0]; z0 = 1e3 * tip[k, 2]
''', '''    sv[f"Q{k}"] = Q[m][:, [0, 2]].astype(np.float32); sv[f"D{k}"] = D[md][:, [0, 2]].astype(np.float32)
    x0 = 1e3 * tip[k, 0]; z0 = 1e3 * tip[k, 2]
''')
s = s.replace('''fig.tight_layout(); fig.savefig(a.out + ".png"); print("saved", a.out + ".png")''', '''fig.tight_layout(); fig.savefig(a.out + ".png"); np.savez_compressed(a.out + ".npz", **sv); print("saved", a.out + ".png", a.out + ".npz")''')
open('mpm_view.py', 'w').write(s); print('patched', n0, '->', len(s))
