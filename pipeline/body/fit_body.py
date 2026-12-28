"""Fit the anatomical body to s11's shoulders and her neck, and dress it. work/body/human.npz -> work/body/fit.npz"""

import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d, gaussian_filter, map_coordinates

H = np.load('work/body/human.npz')
L = np.load('work/light_scene.npz')
f, cx, cy = L['K']
sub = np.load('work/tex/sub.npz')
hv, hq = sub['skin_v'].astype(float), sub['skin_q']
h, q, W, names, J = H['v'], H['q'], H['W'], list(H['names']), dict(zip(H['joint_names'], H['joints']))
AX, AZ = 0.008, 1.612
neck_z = J['neck_01'][0][2]
keep = (h[:, 2] > neck_z - 0.62) & (h[:, 2] < J['head'][0][2] + 0.05)
hand = sum(W[:, names.index(n)] for n in names if n.startswith(('hand_', 'thumb', 'index', 'middle', 'ring', 'pinky'))) > 0.3
print('kept', keep.sum())
ring = lambda p, y, c=1: p[np.abs(p[:, 1] - y) < 0.006]
base = np.stack([h[:, 0], -(h[:, 2] - neck_z), h[:, 1]], 1)
nr_ = keep & (np.abs(base[:, 1] + 0.03) < 0.008) & (np.abs(base[:, 0]) < 0.08)
nc = base[nr_].mean(0)
im = cv2.imread('refs/target.png').astype(float)
bg = np.median(im[40:300, 40:250].reshape(-1, 3), 0)
d = np.abs(cv2.GaussianBlur(im, (0, 0), 1.5) - bg).max(2) > 22
rows = np.arange(925, 1400, 15)
edge = np.array([[np.flatnonzero(d[r])[0], np.flatnonzero(d[r])[-1]] for r in rows], float)


def place(p):
    s, tx, ty = p
    return np.stack([base[:, 0] * s + tx, base[:, 1] * s + ty, (base[:, 2] - nc[2]) * s + AZ + 0.004], 1)


def outline(v):
    p = v[keep & ~hand]
    u = p[:, :2] / p[:, 2:] * f + [cx, cy]
    b = np.round((u[:, 1] - rows[0]) / 15).astype(int)
    ok = (b >= 0) & (b < len(rows))
    lo, hi = np.full(len(rows), 9e3), np.full(len(rows), -9e3)
    np.minimum.at(lo, b[ok], u[ok, 0])
    np.maximum.at(hi, b[ok], u[ok, 0])
    return np.stack([lo, hi], 1)


weight = np.interp(rows, [925, 1150, 1250, 1400], [1, 1, 0.3, 0.1])[:, None]
tries = [
    least_squares(
        lambda p: ((outline(place(p)) - edge).clip(-300, 300) * weight).ravel(),
        [s0, 0.015, t0],
        bounds=([0.86, 0, 0.02], [1.12, 0.03, 0.14]),
        diff_step=0.01,
        loss='soft_l1',
        f_scale=20,
    )
    for s0 in (0.92, 1.0, 1.08)
    for t0 in (0.04, 0.07, 0.1)
]
fit = min(tries, key=lambda r_: r_.cost)
v = place(fit.x)
r0 = outline(v) - edge
print('scale/tx/ty', fit.x.round(3), 'outline error px before warp', np.abs(r0).mean().round(1))
for _ in range(6):
    r = outline(v) - edge
    dx = gaussian_filter1d(r, 2, axis=0, mode='nearest') / f * 1.61
    yy = (rows - cy) / f * 1.61
    side = v[:, 0] > fit.x[1]
    amount = np.where(side, np.interp(v[:, 1], yy, dx[:, 1]), np.interp(v[:, 1], yy, dx[:, 0]))
    half = np.where(side, 0.2, 0.2)
    w = np.clip((np.abs(v[:, 0] - fit.x[1]) - 0.04) / (half - 0.06), 0, 1) * np.clip((v[:, 1] - 0.045) / 0.04, 0, 1)
    v[:, 0] -= amount * w
print('outline error px after', np.abs(outline(v) - edge).mean().round(1))
va = lambda p: np.arctan2(p[:, 0] - AX, -(p[:, 2] - AZ))
vr = lambda p: np.hypot(p[:, 0] - AX, p[:, 2] - AZ)
col = (sub['mask_face'] < 0.5) & (hv[:, 1] > -0.02)
NT, ys = 360, np.linspace(-0.02, 0.16, 91)
a_, r_ = va(hv[col]), vr(hv[col])
g = np.full((91, NT), np.nan)
ti, yi = ((a_ + np.pi) / (2 * np.pi) * NT).astype(int) % NT, np.clip(((hv[col, 1] + 0.02) / 0.002).round().astype(int), 0, 90)
num, den = np.zeros_like(g), np.zeros_like(g)
np.add.at(num, (yi, ti), r_)
np.add.at(den, (yi, ti), 1)
num, den = gaussian_filter(num, 1.6, mode=('nearest', 'wrap')), gaussian_filter(den, 1.6, mode=('nearest', 'wrap'))
rad = num / np.maximum(den, 1e-9)
valid = den > 0.02
for k in range(NT):
    g_ = np.flatnonzero(valid[:, k])
    if len(g_):
        rad[g_[-1] :, k] = rad[max(g_[-1] - 2, g_[0]), k]
        rad[: g_[0], k] = rad[g_[0], k]
rad = gaussian_filter(rad, (3, 5), mode=('nearest', 'wrap'))
la = np.array([ys[np.flatnonzero(valid[:, k])[-1]] if valid[:, k].any() else 0 for k in range(NT)])
print('her neck mesh reaches y', la.min().round(3), la.max().round(3))
np.savez('work/body/neckmap.npz', rad=rad, valid=valid, ys=ys)
ang = (va(v) + np.pi) / (2 * np.pi) * NT
look = lambda m_, y_: map_coordinates(
    np.concatenate([m_, m_[:, :1]], 1), [np.clip((y_ + 0.02) / 0.002, 0, 90), ang % NT], order=1, mode='nearest'
)
CUT = np.where(np.abs(va(v)) < 1.3, 0.062, 0.035)
cutline = 0.062 - 0.027 * np.clip((np.abs(va(v)) - 0.7) / 1.1, 0, 1)
for _ in range(3):
    b_ = (np.abs(v[:, 1] - cutline) < 0.008) & (vr(v) < 0.1)
    a0 = va(v)
    gap_ = look(rad, v[:, 1]) - vr(v)
    v[:, 2] += -(gap_[b_] * np.cos(a0[b_])).mean() * 2
    ang = (va(v) + np.pi) / (2 * np.pi) * NT
cutline = 0.062 - 0.027 * np.clip((np.abs(va(v)) - 0.7) / 1.1, 0, 1)
near = np.clip(1 - (v[:, 1] - cutline - 0.012) / 0.06, 0, 1)
near = near * near * (3 - 2 * near)
out_ = np.clip((0.135 - vr(v)) / 0.05, 0, 1)
near = near * out_ * out_ * (3 - 2 * out_)
have = look(valid.astype(float), v[:, 1])
target = look(rad, np.minimum(v[:, 1], 0.11))
rr = vr(v)
new = rr + (target - rr) * near
print('neck shift mm', (np.abs(new - rr)[near > 0.5] * 1000).mean().round(1))
s_ = new / np.maximum(rr, 1e-6)
v[:, 0] = AX + (v[:, 0] - AX) * s_
v[:, 2] = AZ + (v[:, 2] - AZ) * s_
BOTTOM = 0.345
good = keep & (v[:, 1] < BOTTOM + 0.03) & (v[:, 1] > cutline - 0.004)
qk = good[q].all(1)
quads = q[qk]
used = np.unique(quads)
m_ = np.full(len(v), -1)
m_[used] = np.arange(len(used))
quads, v, W = m_[quads], v[used], W[used]
print('bust verts', len(v))
np.savez(
    'work/body/fit.npz', v=v, q=quads, arm=sum(W[:, names.index(n)] for n in names if n.startswith(('upperarm', 'lowerarm'))), names=names
)
