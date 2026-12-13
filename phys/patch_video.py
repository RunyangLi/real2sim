s = open('render_lib.py').read()
a = '''def draw(img, cam, Wm, F, colors, light=(0.3, -0.8, -0.5), ambient=0.45):
    """Painter's algorithm: faces sorted far to near, flat two-sided shading in the camera frame."""
    uv, z, Pc = cam.project(Wm)
    n = np.cross(Pc[F[:, 1]] - Pc[F[:, 0]], Pc[F[:, 2]] - Pc[F[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-12)
    l = np.asarray(light, float); l /= np.linalg.norm(l)
    shade = ambient + (1.0 - ambient) * np.abs(n @ l)'''
b = '''def draw(img, cam, Wm, F, colors, light=(0.35, 1.0, 0.25), ambient=0.3):
    """Painter's algorithm: faces sorted far to near, flat two-sided shading by a light fixed in the world (Y up)."""
    uv, z, Pc = cam.project(Wm)
    n = np.cross(Wm[F[:, 1]] - Wm[F[:, 0]], Wm[F[:, 2]] - Wm[F[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-12)
    l = np.asarray(light, float); l /= np.linalg.norm(l)
    shade = ambient + (1.0 - ambient) * np.abs(n @ l)'''
assert s.count(a) == 1; s = s.replace(a, b)
s = s.replace('''def new_canvas(cam, bg=(236, 236, 236)):''', '''def checker(x0, x1, z0, z1, y, tile=0.1, c0=(214, 214, 208), c1=(190, 190, 184)):
    """Chequered floor at height y (world, Y up): vertices, faces and face colours."""
    xs = np.arange(np.floor(x0 / tile), np.ceil(x1 / tile)) * tile; zs = np.arange(np.floor(z0 / tile), np.ceil(z1 / tile)) * tile; V, F, C = [], [], []
    for i, x in enumerate(xs):
        for j, z in enumerate(zs):
            k = len(V); V += [(x, y, z), (x + tile, y, z), (x + tile, y, z + tile), (x, y, z + tile)]; F += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
            C += [c0 if (i + j) % 2 == 0 else c1] * 2
    return np.array(V, float), np.array(F), np.array(C, float)


def new_canvas(cam, bg=(236, 236, 236)):''')
open('render_lib.py','w').write(s)

m = open('make_videos.py').read()
a = '''        canvas = RL.new_canvas(cam, (245, 245, 245)); RL.draw(canvas, cam, floor, fF, np.array([[196, 214, 196]] * 2, float), ambient=1.0)
        Vall = np.vstack([skin, rv]); Fall = np.vstack([S["F"], rf + len(skin)]); Call = np.vstack([S["col"], np.tile([170.0, 170.0, 178.0], (len(rf), 1))])
        right = RL.finish(RL.draw(canvas, cam, Vall, Fall, Call), cam)'''
b = '''        canvas = RL.new_canvas(cam, (245, 245, 245)); RL.draw(canvas, cam, floor, fF, np.array([[196, 214, 196]] * 2, float), ambient=1.0)
        nod = RL.draw(canvas.copy(), cam, skin, S["F"], S["col"])                                   # dice alone
        Vall = np.vstack([skin, rv]); Fall = np.vstack([S["F"], rf + len(skin)]); Call = np.vstack([S["col"], np.tile([150.0, 150.0, 160.0], (len(rf), 1))])
        withrod = RL.draw(canvas, cam, Vall, Fall, Call)
        right = RL.finish(cv2.addWeighted(withrod, 0.55, nod, 0.45, 0.0), cam)                     # stick drawn half transparent'''
assert m.count(a) == 1; m = m.replace(a, b)
a = '''    # virtual camera: horizontal, perpendicular to the travel, sees every frame of both
    cen = np.array([d[0].mean(0) for d in data]); tr = cen[-1] - cen[0]; p = np.array([-tr[2], 0.0, tr[0]]); p /= np.linalg.norm(p)
    allp = np.vstack([d[0][::40] for d in data] + [s[::40] for s in skins]); mid = 0.5 * (allp.min(0) + allp.max(0))
    eye = mid + 2.6 * p + np.array([0.0, 0.25, 0.0]); K, R, tv = RL.Camera.look_at(eye, mid, 1.0, 0.0, 0.0)
    q = allp @ R.T + tv; q = q[:, :2] / q[:, 2:3]; lo, hi = q.min(0), q.max(0); f = 0.84 * PANEL / (hi - lo).max(); cxy = PANEL / 2 - f * 0.5 * (lo + hi)
    cam = RL.Camera(np.array([[f, 0, cxy[0]], [0, f, cxy[1]], [0, 0, 1.0]]), R, tv, None, 0.0, 0.0, PANEL, PANEL, 2)
    span = np.r_[allp[:, 0].min() - 0.3, allp[:, 0].max() + 0.3, allp[:, 2].min() - 0.3, allp[:, 2].max() + 0.3]
    floor = np.array([[span[0], yf, span[2]], [span[1], yf, span[2]], [span[1], yf, span[3]], [span[0], yf, span[3]]]); fF = np.array([[0, 1, 2], [0, 2, 3]])
    fc = np.array([[205, 205, 200]] * 2, float)'''
b = '''    # camera following the dataset dice: horizontal view across the travel, 20 deg from above, 0.65 m wide view, same for both panels
    cen = np.array([d[0].mean(0) for d in data]); tr = cen[-1] - cen[0]; p = np.array([-tr[2], 0.0, tr[0]]); p /= np.linalg.norm(p)
    sm = np.array([np.convolve(np.pad(cen[:, j], 3, mode="edge"), np.ones(7) / 7, mode="valid") for j in range(3)]).T   # smoothed target
    D = 2.0; el = np.deg2rad(20.0); dirn = np.cos(el) * p + np.sin(el) * np.array([0.0, 1.0, 0.0]); fpx = PANEL * D / 0.65
    cams = []
    for k in range(nf):
        K, R, tv = RL.Camera.look_at(sm[k] + D * dirn, sm[k], fpx, PANEL / 2, PANEL / 2); cams.append(RL.Camera(K, R, tv, None, 0.0, 0.0, PANEL, PANEL, 2))
    allp = np.vstack([d[0][::40] for d in data] + [s[::40] for s in skins])
    fV, fF, fc = RL.checker(allp[:, 0].min() - 0.6, allp[:, 0].max() + 0.6, allp[:, 2].min() - 0.6, allp[:, 2].max() + 0.6, yf)'''
assert m.count(a) == 1; m = m.replace(a, b)
a = '''    for k in range(nf):
        a = RL.new_canvas(cam); RL.draw(a, cam, floor, fF, fc, ambient=1.0); left = RL.finish(RL.draw(a, cam, data[k][0], data[k][1], data[k][2]), cam)
        b = RL.new_canvas(cam); RL.draw(b, cam, floor, fF, fc, ambient=1.0); right = RL.finish(RL.draw(b, cam, skins[k], Fs, Cs), cam)'''
b = '''    for k in range(nf):
        cam = cams[k]
        a = RL.new_canvas(cam); RL.draw(a, cam, fV, fF, fc, ambient=1.0); left = RL.finish(RL.draw(a, cam, data[k][0], data[k][1], data[k][2]), cam)
        b = RL.new_canvas(cam); RL.draw(b, cam, fV, fF, fc, ambient=1.0); right = RL.finish(RL.draw(b, cam, skins[k], Fs, Cs), cam)'''
assert m.count(a) == 1; m = m.replace(a, b)
m = m.replace('''(PANEL + 16, "仿真（同一虚拟视角）")]''', '''(PANEL + 16, "仿真（同一个跟拍视角）")]''')
m = m.replace('''        if k in (2, 20):''', '''        if k in (2, 4, 20):''')
open('make_videos.py','w').write(m)
