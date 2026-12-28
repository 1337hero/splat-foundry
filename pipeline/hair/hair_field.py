"""Read hair position, direction and density from the splat, in s11 camera space. -> work/hair/field.npz"""

import numpy as np
from scipy.ndimage import gaussian_filter

d = np.load('work/grey/scene.npz')
fit = np.load('work/v_mid.npz')
names = list(d['names'])
L = np.load('work/light_scene.npz')
face = L['face']
a, b = d['vertices'][names.index('b_front')][face], d['vertices'][names.index('a_s11')][face]
ca, cb = a.mean(0), b.mean(0)
u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
R = (u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt).T
t = cb - R @ ca
raw = open('refs/reference_splat.ply', 'rb').read()
e = raw.index(b'end_header\n') + 11
p = np.frombuffer(raw[e:], '<f4').reshape(-1, 14).astype(np.float64)
m = np.exp(float(fit['log_orbit'])) / 7.4599
F = np.array([1, -1, -1])
X = ((p[:, :3] * F + [0, 0, 7.4599]) * m) @ R.T + t
rgb = (p[:, 3:6] * 0.28209479 + 0.5).clip(0, 1)
op = 1 / (1 + np.exp(-p[:, 6]))
s = np.exp(p[:, 7:10]) * m
w, x, y, z = (p[:, 10:14] / np.linalg.norm(p[:, 10:14], axis=1, keepdims=True)).T
M = np.stack(
    [
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ],
    1,
)
k = s.argmax(1)
D = M[np.arange(len(M)), :, k] * F @ R.T
so = np.sort(s, 1)
ratio = so[:, 2] / so[:, 1]
lum = rgb @ [0.2126, 0.7152, 0.0722]
hair = (lum < 0.34) & (so[:, 2] < 0.05)
print('hair blobs', hair.sum(), 'elongation 25/50/75%', np.percentile(ratio[hair], [25, 50, 75]).round(1))
V = 0.004
X, D, op, so, rgb, ratio, lum = (q[hair] for q in (X, D, op, so, rgb, ratio, lum))
org = X.min(0) - 0.03
cell = np.round((X - org) / V).astype(int)
shape = cell.max(0) + 9
flat = np.ravel_multi_index(cell.T, shape)
g = lambda q, sig: gaussian_filter(np.bincount(flat, q, np.prod(shape)).reshape(shape), sig)
cover = op * np.minimum(2 * np.pi * so[:, 1] * so[:, 2] / V**2, 4)
depth = g(cover, 0.8)
wt = cover * np.clip(ratio - 1.3, 0, 4)
T = np.zeros((*shape, 3, 3))
for i in range(3):
    for j in range(i, 3):
        T[..., i, j] = T[..., j, i] = g(wt * D[:, i] * D[:, j], 1.3)
val, vec = np.linalg.eigh(T)
direction = vec[..., 2]
conf = (val[..., 2] - val[..., 1]) / np.maximum(val.sum(-1), 1e-9)
on = depth > 0.3
print('grid', shape, 'filled', on.sum(), 'direction agreement 25/50/75%', np.percentile(conf[on], [25, 50, 75]).round(2))
vert = np.abs(direction[..., 1])[on]
print('verticality median', np.median(vert).round(2))
np.savez(
    'work/hair/field.npz',
    org=org,
    V=V,
    depth=depth.astype(np.float32),
    direction=direction.astype(np.float32),
    conf=conf.astype(np.float32),
    color=(np.stack([g(cover * rgb[:, i], 0.8) for i in range(3)], -1) / np.maximum(depth, 1e-6)[..., None]).astype(np.float32),
    R=R,
    t=t,
    m=m,
)
