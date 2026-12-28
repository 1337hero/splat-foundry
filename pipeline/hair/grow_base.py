"""Grow strands along the hair flow seen in s11 (front) and the splat (everywhere else). -> work/hair/strands_base.npz"""

import sys, numpy as np, cv2
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from hair_common import (
    N,
    PTS,
    STEP,
    V,
    X,
    above,
    cell,
    clum,
    crop,
    cx,
    cy,
    depth,
    direction,
    f,
    field,
    flow,
    front_face,
    hair,
    hn,
    hv,
    inside,
    lum,
    on,
    on_face,
    out,
    part_x,
    proj,
    px,
    reach,
    rng,
    skin,
    srgb,
    sub,
    top,
    trace,
    zf,
)

FRONT, VOLUME, UNDER = (int(x) for x in sys.argv[1:4])
rootable = (sub['mask_face'] < 0.5) & (proj(hv)[:, 1] < 660) & (hv[:, 2] > front_face + 0.03) | (proj(hv)[:, 1] < 235)


def grow(seed):
    c = tuple(cell(seed).T)
    p = proj(seed)
    toward = np.stack([part_x(seed[:, 2]) - seed[:, 0], np.full(len(seed), top[1]) - seed[:, 1] - 0.03, np.zeros(len(seed))], 1)
    toward /= np.linalg.norm(toward, axis=1, keepdims=True)
    d, _, _ = field(seed, toward)
    a, la = trace(seed, d, 170, True)
    b, lb = trace(seed, -d, 230, False)
    keep = la + lb > 14
    res = []
    for i in np.flatnonzero(keep):
        s = np.concatenate([a[i, la[i] : 0 : -1], b[i, : lb[i] + 1]])
        root = s[0]
        h, j = above(root[None])
        g = h[0]
        if g > 0.002 and g < 0.05 and rootable[j[0]]:
            foot = hv[j[0]] + hn[j[0]] * 0.0005
            k = max(3, int(g / STEP * 1.6))
            tau = np.linspace(0, 1, k, endpoint=False)[:, None]
            v = s[min(3, len(s) - 1)] - s[0]
            v /= np.linalg.norm(v) + 1e-9
            m = root - v * g * 0.8
            s = np.concatenate([(1 - tau) ** 2 * foot + 2 * tau * (1 - tau) * m + tau**2 * root, s])
        res.append(s)
    return res


def resample(s):
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]
    t = np.linspace(0, l[-1], PTS)
    return np.stack([np.interp(t, l, s[:, i]) for i in range(3)], 1)


ys, xs = np.nonzero(hair)
k = rng.integers(len(ys), size=FRONT)
u = np.stack([xs[k] + rng.random(FRONT), ys[k] + rng.random(FRONT)], 1)
zz = zf[ys[k], xs[k]] + rng.random(FRONT) ** 1.5 * 0.011 - 0.001
seeds = np.concatenate([(u - [cx, cy]) / f * zz[:, None], zz[:, None]], 1)
h, _ = above(seeds)
seeds = seeds[h > 0.001]
facey = inside.copy()
ip = np.clip(px.astype(int), 0, N - 1)
facey &= (skin[ip[:, 1], ip[:, 0]] > 0) & (X[:, 2] < hv[:, 2].min() + 0.085)
shirt = (clum > 0.27) | (
    (X[:, 1] > hv[:, 1].max() + 0.0) & (X[:, 2] < np.median(hv[:, 2]) - 0.01) & (np.abs(px[:, 0] - 704) < 330) & (px[:, 1] > 1290)
)
ok = (out > 0.0015) & ~facey & ~shirt
w = np.clip(depth[tuple(on.T)], 0.3, 1.5) * ok
k = rng.choice(len(on), VOLUME, p=w / w.sum())
vol = X[k] + rng.uniform(-0.5, 0.5, (VOLUME, 3)) * V
S = [resample(s[: max(12, int(len(s) * (1 - rng.beta(1.2, 5) * 0.8)))]) for s in grow(np.concatenate([seeds, vol]))]
scalp = np.flatnonzero(
    (np.abs(hv[:, 0] - part_x(hv[:, 2])) < 0.016) & (hn[:, 1] < -0.35) & (proj(hv)[:, 1] < 232) & (hv[:, 2] < top[2] + 0.07)
)
k = rng.choice(scalp, 14000)
root = hv[k] + hn[k] * 0.0006 + rng.normal(0, 0.0007, (14000, 3))
way = (
    np.stack([np.sign(root[:, 0] - part_x(root[:, 2]) + rng.normal(0, 0.001, 14000)), np.full(14000, -0.1), np.zeros(14000)], 1)
    + hn[k] * 0.75
)
way /= np.linalg.norm(way, axis=1, keepdims=True)
cr, lr = trace(root, way, 230, False, 45)
S += [resample(cr[i, : lr[i] + 1]) for i in np.flatnonzero(lr > 25)]
hy = proj(hv)
ear = hv[sub['mask_face'] < 0.5]
low = 640
hairline = (sub['mask_face'] < 0.5) & (hy[:, 1] < low) & (hv[:, 2] > front_face + 0.062) & (hn[:, 1] < 0.35)
flank = np.flatnonzero(hairline)
k = rng.choice(flank, 32000)
root = hv[k] + hn[k] * 0.0006 + rng.normal(0, 0.0008, (32000, 3))
way = hn[k] * 0.5 + direction[tuple(cell(root).T)] * np.sign(direction[tuple(cell(root).T)][:, 1:2] + 1e-6) * 0.8 + np.array([0, 0.35, 0.1])
way /= np.linalg.norm(way, axis=1, keepdims=True)
cr, lr = trace(root, way, 220, False, 70)
n0 = len(S)
S += [resample(cr[i, : lr[i] + 1]) for i in np.flatnonzero(lr > 25)]
print('scalp strands', len(S) - n0)
S = np.stack(S)
S = gaussian_filter1d(S, 1.2, axis=1, mode='nearest')
length = np.linalg.norm(np.diff(S, axis=1), axis=2).sum(1)
S = S[(length > 0.03) & (length < 0.75)]
print('strands', len(S), 'length cm 10/50/90%', (np.percentile(length, [10, 50, 90]) * 100).round(1))
k = rng.integers(len(S), size=UNDER)
U = S[k]
h, i = above(U.reshape(-1, 3))
h, i = h.reshape(U.shape[:2]), i.reshape(U.shape[:2])
drop = np.clip(h - 0.0015, 0, 0.03) * rng.uniform(0.15, 0.8, (UNDER, 1))
drop = gaussian_filter1d(np.where(h < 0.05, drop, 0), 2, axis=1)
U = U - gaussian_filter1d(hn[i], 2, axis=1) * drop[..., None]
S = np.concatenate([S, U])
t = np.linspace(0, 1, PTS)
bad = (reach[tuple(cell(S.reshape(-1, 3)).T)].reshape(S.shape[:2]).max(1) > 0.04) | (
    on_face(S.reshape(-1, 3)).reshape(S.shape[:2])[:, 10:].mean(1) > 0.3
)
S = S[~bad]
print('dropped stray', bad.sum())
sign = np.concatenate([S[:, 22], S[:, 34]], 1)
guide = rng.choice(len(S), 2600, replace=False)
dg, near = cKDTree(sign[guide]).query(sign, workers=-1)
pull = (np.clip(1.3 - dg / 0.035, 0, 1) * rng.uniform(0.45, 0.97, len(S)))[:, None] * np.clip((t - 0.12) / 0.88, 0, 1)[None] ** 0.9
S += (S[guide[near]] - S) * pull[..., None]
wave = gaussian_filter1d(rng.normal(size=S.shape), 6, axis=1, mode='nearest')
wave /= wave.std()
S += wave * (0.00035 + 0.0011 * t**2)[None, :, None]
fly = rng.random(len(S)) < 0.025
wild = gaussian_filter1d(rng.normal(size=S[fly].shape), 9, axis=1, mode='nearest')
wild = wild / wild.std() * 0.0045 * t[None, :, None]
S[fly] += wild
back = np.median(srgb[40:300, 40:250].reshape(-1, 3), 0)
empty = np.abs(srgb - back).max(2) < 0.085
empty[930:] = False
far = cv2.distanceTransform((~hair).astype(np.uint8), cv2.DIST_L2, 5)
frontv = hv[hv[:, 2] < np.median(hv[:, 2]) + 0.03]
coarse = np.stack(np.meshgrid(np.arange(0, N, 8), np.arange(0, N, 8)), -1).reshape(-1, 2).astype(float)
_, j = cKDTree(proj(frontv)).query(coarse, k=4)
headz = cv2.resize(frontv[j, 2].min(1).reshape(N // 8, N // 8).astype(np.float32), (N, N))


def outside(x):
    p = proj(x).astype(int)
    ok = (p >= 0).all(1) & (p < N).all(1)
    p = np.clip(p, 0, N - 1)
    a, b = p[:, 1], p[:, 0]
    return ok & (far[a, b] > 2.2) & (empty[a, b] | (~empty[a, b] & (x[:, 2] < headz[a, b] + 0.004) & (a < 1300)))


rel = cv2.GaussianBlur(np.log(np.clip(lum, 0.02, 1)), (0, 0), 1.8) - cv2.GaussianBlur(np.log(np.clip(lum, 0.02, 1)), (0, 0), 14)
pq = np.clip(proj(S.reshape(-1, 3)).astype(int), 0, N - 1)
lit = hair[pq[:, 1], pq[:, 0]] & (S.reshape(-1, 3)[:, 2] < zf[pq[:, 1], pq[:, 0]] + 0.012)
push = gaussian_filter1d(np.where(lit, np.clip(-rel[pq[:, 1], pq[:, 0]] * 0.016, -0.006, 0.010), 0).reshape(S.shape[:2]), 2, axis=1)
S = S * (1 + push / S[..., 2])[..., None]
o = outside(S.reshape(-1, 3)).reshape(S.shape[:2])
stray = rng.random(len(S)) < 0.012
o[stray] = False
o &= np.roll(o, -1, axis=1) | (np.arange(PTS) == PTS - 1)
first = np.where(o.any(1), o.argmax(1), PTS)
keepers = first > 9
cut = np.flatnonzero(keepers & (first < PTS))
print('cut to photo gaps', len(cut), 'removed', (~keepers).sum())
for i in cut:
    S[i] = resample(S[i, : first[i]])
S = S[keepers]
h, i = above(S.reshape(-1, 3))
S = (S.reshape(-1, 3) + hn[i] * np.where(h < 0.0006, np.clip(0.0006 - h, 0, 0.01), 0)[:, None]).reshape(S.shape)
line = crop([(566, 40), (573, 100), (570, 180), (548, 250), (508, 315), (460, 385), (415, 438)]).astype(float)
l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
tt = np.linspace(0, l[-1], PTS)
line = np.stack([gaussian_filter1d(np.interp(tt, l, line[:, i]), 2, mode='nearest') for i in (0, 1)], 1)
loose = []
rayz = hv[(hv[:, 2] < np.median(hv[:, 2]))]
rp = cKDTree(proj(rayz))
for _ in range(22):
    p = line + rng.normal(0, 1.2, 2) * (1 - t[:, None] * 0.5) + gaussian_filter1d(rng.normal(size=(PTS, 2)), 6, axis=0) * 2
    _, j = rp.query(p, k=6)
    zc = gaussian_filter1d(rayz[j, 2].min(1), 3) - 0.0012 - 0.004 * np.sin(np.pi * t) ** 1.0
    e = np.concatenate([(p - [cx, cy]) / f * zc[:, None], zc[:, None]], 1)
    loose.append(resample(e[: rng.integers(26, PTS + 1)]))
kind = np.r_[np.zeros(len(S)), np.ones(len(loose))].astype(int)
S = np.concatenate([S, np.stack(loose)])
brow = np.zeros((N, N), bool)
m = sub['mask_brows'] > 0.5
bp = proj(hv[m])
cand = np.clip(bp.round().astype(int), 0, N - 1)
area = np.zeros((N, N), np.uint8)
area[cand[:, 1], cand[:, 0]] = 1
area = cv2.dilate(area, np.ones((5, 5)))
base = cv2.GaussianBlur(lum, (0, 0), 14)
brow = (area > 0) & (lum < base * 0.86) & (lum < 0.5) & (skin > 0)
ys, xs = np.nonzero(brow)
k = rng.integers(len(ys), size=420)
p = np.stack([xs[k], ys[k]], 1) + rng.random((420, 2))
mid = 704
o = flow[ys[k], xs[k]]
o = o * np.sign((o * np.stack([np.sign(p[:, 0] - mid), np.full(len(p), -0.4)], 1)).sum(1))[:, None]
brows = []
for i in range(len(p)):
    ln = rng.uniform(9, 20)
    q = p[i] + o[i] * np.linspace(-0.35, 0.65, PTS)[:, None] * ln
    _, j = rp.query(q, k=4)
    zc = gaussian_filter1d(rayz[j, 2].mean(1), 6) - 0.0002 - 0.0005 * np.sin(np.pi * np.linspace(0, 0.8, PTS))
    brows.append(np.concatenate([(q - [cx, cy]) / f * zc[:, None], zc[:, None]], 1))
S = np.concatenate([S, np.stack(brows)])
kind = np.r_[kind, np.full(len(brows), 2)]
base = np.load('work/tex/base.npz')
bv = base['v']
Q, tile = base['Q'], base['tile']
sk = Q[tile == 1001]
so = base['sockets']
lashes = []
for te in (1002, 1004):
    ball = bv[np.unique(Q[tile == te])]
    c = ball.mean(0)
    mx = sk[so[sk].any(1) & ~so[sk].all(1)]
    r = np.unique(mx[~so[mx]])
    r = r[np.linalg.norm(bv[r] - c, axis=1) < 0.025]
    mid_y = np.median(bv[r, 1])
    for upper, count, size in ((True, 130, 0.0082), (False, 70, 0.0042)):
        e = r[(bv[r, 1] < mid_y) == upper]
        e = e[np.argsort(bv[e, 0])]
        P = bv[e]
        w = np.linspace(0, 1, len(P))
        for a in rng.uniform(0.05, 0.95, count):
            root = np.array([np.interp(a, w, P[:, i]) for i in range(3)])
            side = (root[0] - c[0]) / 0.013
            dv = np.array([side * 0.55 + rng.normal(0, 0.1), 0.12 if upper else 0.45, -1.0])
            dv /= np.linalg.norm(dv)
            ln = size * rng.uniform(0.65, 1.1) * (1 + 0.2 * side * np.sign(c[0] - bv[:, 0].mean())) * np.clip(min(a, 1 - a) * 8, 0.5, 1)
            s = np.linspace(0, 1, PTS)[:, None]
            lashes.append(root + dv * ln * s + np.array([0, -1.0 if upper else 0.35, 0]) * ln * 0.75 * s**2)
S = np.concatenate([S, np.stack(lashes)])
kind = np.r_[kind, np.full(len(lashes), 3)]
ratio = np.log(np.clip(cv2.GaussianBlur(lum, (0, 0), 0.8), 0.02, 1) / np.clip(cv2.GaussianBlur(lum, (0, 0), 16), 0.02, 1))
mid = S[:, 6:34]
q = np.clip(proj(mid.reshape(-1, 3)).astype(int), 0, N - 1)
vis = hair[q[:, 1], q[:, 0]] & (mid.reshape(-1, 3)[:, 2] < zf[q[:, 1], q[:, 0]] + 0.012)
r = np.where(vis, ratio[q[:, 1], q[:, 0]], 0).reshape(mid.shape[:2])
cnt = vis.reshape(mid.shape[:2]).sum(1)
shade = r.sum(1) / np.maximum(cnt, 1)
clump = rng.normal(0, 1, 3500)
_, gi = cKDTree(S[rng.choice(len(S), 3500), 22]).query(S[:, 22], workers=-1)
spread = shade[cnt > 10].std()
shade = np.where(cnt > 10, shade, clump[gi] * spread) + rng.normal(0, spread * 0.5, len(S))
print('shade spread', spread.round(3))
np.savez('work/hair/strands_base.npz', p=S.astype(np.float32), kind=kind, shade=shade.astype(np.float32))
print('total', len(S), 'loose', len(loose), 'brow', len(brows), 'lash', len(lashes), 'nan', np.isnan(S).sum())
