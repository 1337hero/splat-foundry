"""Move baked shine out of the color map, clean edges, even out leftover light, add grain to filled areas. usage: skin_finish.py <evening 0..1>"""

import sys, numpy as np, cv2

W = 'work/tex/'
keep_even = float(sys.argv[1])
r = dict(np.load(W + 'raw.npz'))
a = r['skin'].copy()
u = np.load(W + 'uvmask.npz')
brows, orbital, lips, sockets, nose, face = np.moveaxis(u['masks'], -1, 0)
known = np.load(W + 'known.npy')
Y = np.array([0.2126, 0.7152, 0.0722], np.float32)
G = lambda x, s: cv2.GaussianBlur(x.astype(np.float32), (0, 0), s)
special = np.clip(G(np.maximum.reduce([brows, orbital, lips, sockets]) > 0.3, 10) * 1.6, 0, 1)
special = np.maximum(special, cv2.dilate((np.maximum.reduce([brows, orbital, lips, sockets]) > 0.3).astype(np.float32), np.ones((9, 9))))
plain = (1 - special) * known


def blur(x, s):
    w = G(plain, s) + 1e-4
    return G(x * plain[..., None], s) / w[..., None] if x.ndim == 3 else G(x * plain, s) / w


hue = np.median((a[..., 2] / a[..., 0])[plain > 0.9])
low = blur(a, 9)
target = min(hue, 0.62)
white = np.clip((low[..., 2] - target * low[..., 0]) / (1 - target), 0, 0.12) * G(plain, 6)
a = np.maximum(a - white[..., None], 0.01)
shine = np.clip(white / 0.07, 0, 1) * 0.6
lum = a @ Y
near = blur(lum, 10)
sure = np.clip(G(plain, 10) * 5, 0, 1)
over = np.clip(near * 1.18 / np.maximum(lum, 1e-4), 0, 1) * sure + 1 - sure
a *= (over * (1 - special) + special)[..., None]
under = np.clip(near * 0.72 / np.maximum(a @ Y, 1e-4), 1, 4)
a *= (under * (1 - special) + special)[..., None]
broad = blur(a @ Y, 32)
mid = np.median((a @ Y)[plain > 0.9])
a *= ((mid / np.maximum(broad, 1e-3)) ** (keep_even * np.clip(G(plain, 20) * 1.3, 0, 1)))[..., None]
neck = np.clip(1 - G(face > 0.5, 8) * 1.3, 0, 1) * 0.85 * (1 - special)
wide = G(a, 40)
a = a * (1 - neck[..., None]) + wide * neck[..., None]
rows = np.arange(a.shape[0], dtype=np.float32)[:, None]
brow = np.clip((690 - rows) / 50, 0, 1) * (1 - special) * np.clip(G(plain, 14) * 1.5, 0, 1)
even = blur(a, 22)
tone = np.median(a[(plain > 0.9) & (rows > 700) & (rows < 1100)], 0)
a *= (tone / np.maximum(even, 1e-3)) ** (0.8 * brow[..., None])
lum = a @ Y
fine = np.log(np.maximum(lum, 1e-3)) - np.log(np.maximum(blur(lum, 5), 1e-3))
std = fine[plain > 0.95].std()
rng = np.random.default_rng(3)
g = rng.normal(size=lum.shape).astype(np.float32)
g = G(g, 1.1) - G(g, 4)
g *= std / g.std()
a *= np.exp(g * np.maximum(1 - known, neck) * 0.8)[..., None]
pores = np.clip(0.5 + np.where(known[...] > 0.5, fine, g) * (1 - special) * 2.5, 0, 1)
print('shine moved: mean %.3f max %.3f; grain %.3f; hue %.2f' % (white[plain > 0.9].mean(), white.max(), std, hue))
for e in ('left_eye', 'right_eye'):
    x = r[e]
    l = x @ Y
    print(e, 'albedo 5/50/99%', np.percentile(l, [5, 50, 99]).round(2))
r.update(skin=a.astype(np.float32), shine=shine.astype(np.float32), pores=pores.astype(np.float32))
np.savez(W + 'finished.npz', **r)
cv2.imwrite(
    W + 'finished.png',
    cv2.resize(
        (np.hstack([a[380:1560, 500:1550].clip(0, 1) ** (1 / 2.2), np.repeat(shine[380:1560, 500:1550, None], 3, 2)]) * 255).astype(
            np.uint8
        )[..., ::-1],
        None,
        fx=0.7,
        fy=0.7,
        interpolation=cv2.INTER_AREA,
    ),
)
