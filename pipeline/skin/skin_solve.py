"""Recover unlit skin and eye color by rendering, comparing with s11 and correcting. usage: skin_solve.py <iterations>"""

import json, os, subprocess, sys, numpy as np, cv2

S, N = 2048, 1408
W = os.getcwd() + '/work/tex/'
d = np.load('work/light_scene.npz')
f, cx, cy = d['K']
ref = d['linear'].astype(np.float32)
m = np.load(W + 'sub.npz')
rig = json.load(open('work/rig.json'))
flat = np.array([0.46, 0.27, 0.19]) * rig['tint']
Y = np.array([0.2126, 0.7152, 0.0722], np.float32)


def raster(xy, attr, size, depth=None):
    """Barycentric fill of small triangles, vectorised across triangles. xy (T,3,2) pixels, attr (T,3,C)."""
    lo = np.ceil(xy.min(1) - 0.5).astype(int)
    hi = np.floor(xy.max(1) - 0.5).astype(int)
    a, b, c = xy[:, 0], xy[:, 1], xy[:, 2]
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(den) > 1e-9
    out = np.zeros((size, size, attr.shape[2]), np.float32)
    hit = np.zeros((size, size), bool)
    zb = np.full((size, size), np.inf, np.float32)
    span = (hi - lo).max(0)
    for dy in range(span[1] + 1):
        for dx in range(span[0] + 1):
            k = np.flatnonzero(ok & (lo[:, 0] + dx <= hi[:, 0]) & (lo[:, 1] + dy <= hi[:, 1]))
            px, py = lo[k, 0] + dx, lo[k, 1] + dy
            X, Yy = px + 0.5, py + 0.5
            u = ((b[k, 1] - c[k, 1]) * (X - c[k, 0]) + (c[k, 0] - b[k, 0]) * (Yy - c[k, 1])) / den[k]
            w = ((c[k, 1] - a[k, 1]) * (X - c[k, 0]) + (a[k, 0] - c[k, 0]) * (Yy - c[k, 1])) / den[k]
            t = 1 - u - w
            e = -1e-4
            q = (u >= e) & (w >= e) & (t >= e) & (px >= 0) & (py >= 0) & (px < size) & (py < size)
            k, px, py, u, w, t = (x[q] for x in (k, px, py, u, w, t))
            val = attr[k, 0] * u[:, None] + attr[k, 1] * w[:, None] + attr[k, 2] * t[:, None]
            if depth is None:
                out[py, px] = val
                hit[py, px] = True
            else:
                z = val[:, depth]
                o = np.argsort(-z)
                px, py, z, val = px[o], py[o], z[o], val[o]
                n = z < zb[py, px]
                out[py[n], px[n]] = val[n]
                zb[py[n], px[n]] = z[n]
                hit[py[n], px[n]] = True
    return out, hit


def tris(q):
    return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def project(v):
    return v[..., :2] / v[..., 2:] * f + [cx, cy]


zattr, zxy = [], []
for n in ('skin', 'left_eye', 'right_eye'):
    t = tris(m[n + '_q'])
    zxy.append(project(m[n + '_v'][t]))
    zattr.append(m[n + '_v'][t][..., 2:])
zmap = raster(np.concatenate(zxy), np.concatenate(zattr), N, 0)[0][..., 0]


def surface(n):
    v, q, uv = m[n + '_v'], m[n + '_q'], m[n + '_uv']
    t = tris(q)
    tuv = np.concatenate([uv[:, [0, 1, 2]], uv[:, [0, 2, 3]]])
    fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    vn = np.zeros_like(v)
    for c in range(3):
        np.add.at(vn, t[:, c], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    face = -(vn * v).sum(1) / np.linalg.norm(v, axis=1)
    face *= np.sign(np.median(face[(v[:, 2] < np.percentile(v[:, 2], 20))]))
    masks = [m['mask_' + a] for a in ('brows', 'orbital', 'lips', 'sockets', 'nose', 'face')] if n == 'skin' else []
    a, hit = raster(
        np.stack([tuv[..., 0] * S, (1 - tuv[..., 1]) * S], -1), np.concatenate([v, face[:, None], *[x[:, None] for x in masks]], 1)[t], S
    )
    xy = project(a[..., :3] + [0, 0, 1e-9]).astype(np.float32)
    xy[~hit] = -99
    z = cv2.remap(zmap, xy[..., 0] - 0.5, xy[..., 1] - 0.5, cv2.INTER_NEAREST)
    return dict(xy=xy, hit=hit, facing=a[..., 3], seen=hit & (a[..., 2] < z + 0.0012) & (a[..., 3] > 0.12), masks=a[..., 4:])


surf = {n: surface(n) for n in ('skin', 'left_eye', 'right_eye')}
take = lambda im, n: cv2.remap(
    im.astype(np.float32), surf[n]['xy'][..., 0] - 0.5, surf[n]['xy'][..., 1] - 0.5, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT
)
crop = lambda pts: np.array(pts) / 2 + [480, 200]
outline = crop(
    [
        (600, 105),
        (680, 135),
        (745, 205),
        (800, 300),
        (832, 400),
        (850, 520),
        (864, 640),
        (842, 740),
        (828, 860),
        (795, 960),
        (745, 1040),
        (705, 1180),
        (650, 1340),
        (340, 1340),
        (290, 1200),
        (195, 1080),
        (140, 985),
        (105, 880),
        (132, 800),
        (122, 680),
        (102, 560),
        (116, 500),
        (165, 440),
        (215, 385),
        (340, 278),
        (465, 200),
        (540, 125),
    ]
)
valid = np.zeros((N, N), np.uint8)
cv2.fillPoly(valid, [outline.round().astype(np.int32)], 1)
cv2.polylines(valid, [crop([(572, 50), (573, 150), (556, 230), (511, 310), (462, 383), (410, 445)]).round().astype(np.int32)], False, 0, 13)
trust = np.clip(cv2.distanceTransform(valid, cv2.DIST_L2, 5) / 9, 0, 1)


def render(tex, out, size=N, samples=40, *extra):
    subprocess.run(
        [
            'blender',
            '-b',
            '-P',
            'pipeline/skin/face_render.py',
            '--',
            tex,
            'work/rig.json',
            str(size),
            str(samples),
            W + out,
            *map(str, extra),
        ],
        check=True,
        stdout=open(W + out + '.log', 'w'),
        stderr=subprocess.STDOUT,
    )
    return np.load(W + out + '.npy')[..., :3]


albedo = {n: np.broadcast_to(flat if n == 'skin' else np.array([0.2, 0.19, 0.17]), (S, S, 3)).astype(np.float32).copy() for n in surf}


def fill(a, w):
    """Weighted pyramid fill: keeps a where w is 1, blends smoothly to neighbours where it is 0."""
    levels = [(a * w[..., None], w)]
    while levels[-1][1].shape[0] > 4:
        x, y = levels[-1]
        levels.append((cv2.pyrDown(x), cv2.pyrDown(y)))
    x, y = levels[-1]
    est = x / np.maximum(y, 1e-6)[..., None]
    for x, y in levels[-2::-1]:
        up = cv2.pyrUp(est, dstsize=y.shape[::-1])
        k = np.clip(y, 0, 1)[..., None]
        est = np.where(y[..., None] > 1e-4, x / np.maximum(y, 1e-4)[..., None], up) * k + up * (1 - k)
    return est


def complete(n):
    a, q = albedo[n], surf[n]
    w = np.where(q['seen'], take(trust, n).clip(0, 1) if n == 'skin' else 1, 0).astype(np.float32) * np.clip(
        (q['facing'] - 0.15) / 0.25, 0, 1
    )
    if n == 'skin':
        wm = w[:, ::-1] * (1 - w)
        mix = (a * w[..., None] + a[:, ::-1] * wm[..., None]) / np.maximum(w + wm, 1e-5)[..., None]
        a, w = mix, np.clip(w + wm, 0, 1)
    else:
        w = w * np.clip((cv2.distanceTransform(q['seen'].astype(np.uint8), cv2.DIST_L2, 5) - 14) / 14, 0, 1) * (1 - glint[n])
    return fill(a.astype(np.float32), w.astype(np.float32)), w


lum = (ref @ Y).astype(np.float32)
spot = np.zeros((N, N), np.uint8)
for c in (crop([(240, 503)]), crop([(666, 492)])):
    cv2.circle(spot, tuple(c[0].round().astype(int).tolist()), 11, 1, -1)
spot = cv2.dilate(((spot > 0) & (lum > 0.11)).astype(np.uint8), np.ones((3, 3))).astype(np.float32)
glint = {n: take(spot, n).clip(0, 1) for n in surf}
save = lambda name: np.savez(W + name, **{k: v.astype(np.float32) for k, v in albedo.items()})
shine = render('black', 'shine', N, 40, 0, 'no_cornea')
known = None
for it in range(int(sys.argv[1])):
    save('current.npz')
    r = render(W + 'current.npz', f'it{it}', N, 32, 0, 'fast', 'no_cornea')
    on = (valid > 0) & (trust > 0.99)
    e = np.log((r @ Y).clip(1e-3) / (ref @ Y).clip(1e-3))
    print(f'pass {it}: mean error {100 * np.abs(e[on]).mean():.1f}%', flush=True)
    step = np.clip((ref - shine).clip(0.004) / (r - shine).clip(0.004), 0.15, 4)
    for n in surf:
        g = take(step, n)
        albedo[n] = np.where(surf[n]['seen'][..., None], albedo[n] * np.maximum(g, 0.1) ** 0.9, albedo[n]).clip(0.004, 0.92)
        albedo[n], w = complete(n)
        known = w if n == 'skin' else known
    if it == int(sys.argv[1]) - 1:
        np.save(W + 'known.npy', known)
np.savez(W + 'uvmask.npz', masks=surf['skin']['masks'].astype(np.float32), hit=surf['skin']['hit'])
save('raw.npz')
cv2.imwrite(
    W + 'raw.png',
    (cv2.resize(albedo['skin'], (1400, 1400), interpolation=cv2.INTER_AREA).clip(0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[..., ::-1],
)
