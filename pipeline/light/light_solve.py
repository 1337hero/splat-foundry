"""Find the fewest lights whose plain-skin render reproduces s11's shading. usage: light_solve.py <rig.json>"""

import glob, json, sys, numpy as np, cv2
from scipy.optimize import nnls

R = 352
d = np.load('work/light_scene.npz')
v, (f, cx, cy) = d['vertices'], d['K']
p = (v[:, :2] / v[:, 2:] * f + [cx, cy]) * R / 1408
lab = np.zeros((R, R), np.uint8)
q = d['quads']
bad = d['eyes'] | d['lips'] | d['brows'] | d['orbital']
for i in np.argsort(-v[q].mean(1)[:, 2]):
    cv2.fillConvexPoly(lab, (p[q[i]] * 16).round().astype(np.int32), 2 if bad[q[i]].any() else 1 if d['skin'][q[i]].all() else 2, shift=4)
ref = cv2.resize(d['linear'], (R, R), interpolation=cv2.INTER_AREA)
files = sorted(glob.glob('work/basis/*.npy'))
names = [x.split('/')[-1][:-4] for x in files]
B = np.stack([np.load(x)[..., :3] for x in files])
amb = B[names.index('amb')]
hue = lambda x: x[..., 0] / np.maximum(x[..., 2], 1e-4)
mask = (lab == 1) & (hue(ref) > 1.9) & (ref[..., 0] > 0.12) & (hue(amb) > 1.7) & (amb[..., 0] > 0.1)
y = (ref @ [0.2126, 0.7152, 0.0722]).astype(np.float32)
strands = cv2.morphologyEx(y, cv2.MORPH_CLOSE, np.ones((9, 9))) > 1.22 * y
chin = p[d['face'] & d['skin'], 1].max()
rows = np.arange(R)[:, None]
strands &= rows < p[d['eyes'], 1].mean()
mask &= ~cv2.dilate(strands.astype(np.uint8), np.ones((3, 3))).astype(bool) & (rows < chin + 45)
mask = cv2.erode(mask.astype(np.uint8), np.ones((5, 5)), borderValue=0).astype(bool)
np.save('work/skin_mask.npy', mask)


def soft(x):
    w = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.5)
    return cv2.GaussianBlur((x * mask[..., None]).astype(np.float32), (0, 0), 1.5)[mask] / w[mask][:, None]


target = soft(ref)
A = np.stack([soft(b) for b in B])
importance = np.where(np.nonzero(mask)[0] > chin, 0.5, 1.0)[:, None]
weight = importance / target
print('pixels', mask.sum(), 'lights', len(names))


def fit(ids, rounds=4):
    g = np.ones(3)
    for _ in range(rounds):
        M = (A[ids] * g * weight).reshape(len(ids), -1)
        w, r = nnls(M.T, np.repeat(importance[:, 0], 3))
        m = np.tensordot(w, A[ids], 1)
        g = (target * m * weight**2).sum(0) / (m * m * weight**2).sum(0)
    k = g[1]
    return w * k, g / k, np.sqrt((((m * g - target) * weight) ** 2).sum() / 3 / (importance**2).sum())


lum = np.tensordot(A * weight, np.ones(3) / 3, 1)
G = lum @ lum.T
h = lum @ importance[:, 0]
n = (importance**2).sum()
ia = names.index('amb')


def score(ids):
    try:
        w = np.linalg.solve(G[np.ix_(ids, ids)], h[ids])
    except np.linalg.LinAlgError:
        return 9
    return np.sqrt(max(0, (w @ G[np.ix_(ids, ids)] @ w - 2 * w @ h[ids] + n) / n)) if (w > 0).all() else 9


lights = [i for i in range(len(names)) if i != ia]
one = min(([i, ia] for i in lights), key=score)
pairs = sorted(([i, j, ia] for i in lights for j in lights if i < j), key=score)
for t, ids in (
    ('ambient only', [ia]),
    ('key+ambient', one),
    *(('key+fill+ambient', x) for x in pairs[:4]),
    ('every light', list(range(len(names)))),
):
    w, g, e = fit(ids)
    keep = [(names[i], round(float(x), 3)) for i, x in zip(ids, w) if x > 1e-3]
    print(f'{t}: rms {e * 100:.1f}%', keep[:8], 'tint', g.round(2))
w, g, e = fit(pairs[0])
rig = dict(
    lights=[dict(zip(('az', 'el', 'size'), map(float, names[i].split('_'))), power=50 * float(x)) for i, x in zip(pairs[0][:2], w)],
    ambient=float(w[2]),
    tint=g.tolist(),
)
json.dump(rig, open(sys.argv[1], 'w'), indent=1)
m = np.tensordot(w, B[pairs[0]], 1) * g
srgb = lambda x: (np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 1e-6) ** (1 / 2.4) - 0.055).clip(0, 1) * 255).astype(np.uint8)[
    ..., ::-1
]
Y = np.array([0.2126, 0.7152, 0.0722])
err = np.log2(np.maximum(m @ Y, 1e-4) / np.maximum(ref @ Y, 1e-4))
t = (err / 1.2).clip(-1, 1)[..., None]
ratio = np.where(t > 0, 255 - t * np.array([255, 255, 40]), 255 + t * np.array([40, 255, 255])).astype(np.uint8)
ratio[~mask] = 40
ys, xs = np.nonzero(mask)
e2 = err[mask]
mid = (p[d['lips'], 0].min() + p[d['lips'], 0].max()) / 2
eye = p[d['eyes'], 1].mean()
lip = p[d['lips'], 1].mean()
for n, k in dict(
    forehead=ys < eye - 8,
    nose=(ys > eye) & (ys < lip - 12) & (abs(xs - mid) < 14),
    cheek_left=(ys > eye) & (ys < lip) & (xs < mid - 14),
    cheek_right=(ys > eye) & (ys < lip) & (xs > mid + 14),
    chin=(ys > lip) & (ys < chin - 4) & (abs(xs - mid) < 25),
    jaw=(ys > lip) & (ys < chin) & (abs(xs - mid) >= 25),
    neck=(ys > chin) & (ys < chin + 45),
).items():
    print(f'  {n}: {k.sum()} px, render vs photo {100 * (2 ** e2[k].mean() - 1):+.0f}%, spread {100 * (2 ** e2[k].std() - 1):.0f}%')
crop = lambda x: cv2.resize(x[20:300, 80:290], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
cv2.imwrite('work/solve.png', np.hstack([crop(srgb(ref)), crop(srgb(m)), crop(ratio)]))
