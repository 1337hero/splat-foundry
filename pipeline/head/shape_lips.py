"""Shape the lips, then collect everything step 2 needs in s11 camera space: head mesh, hair and body stand-in points, skin mask."""

import numpy as np, cv2
from gnm.shape import gnm_numpy

N = 1408
UP = np.array([0, -1.0, 0])
d = dict(np.load('work/grey/scene.npz'))
fit = np.load('work/v_mid.npz')
names = list(d['names'])
T, Q = d['triangles'], d['quads']
g = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
grp = lambda n: np.asarray(g.vertex_group_mask(n)).astype(bool)
upper, lower, skin, face = d['upper_lip'], d['lower_lip'], d['skin'], grp('hockey_mask') & d['skin']


def align(a, b):
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    r = (u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt).T
    return r, cb - r @ ca


def normals(v):
    n = np.zeros_like(v)
    f = np.cross(v[T[:, 1]] - v[T[:, 0]], v[T[:, 2]] - v[T[:, 0]])
    for c in range(3):
        np.add.at(n, T[:, c], f)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def shape_lips(v):
    """Close the seam (with slight overlap for subdivision) and raise the lips from a crisp border."""
    x = v.copy()
    lips = (upper | lower) & skin
    mid = x[lips].mean(0)
    half = np.abs(x[lips, 0] - mid[0]).max()
    xs = np.linspace(-half, half, 41)
    near = lambda m, c: x[m & skin & (np.abs(x[:, 0] - mid[0] - c) < half / 14), 1]
    top = np.array([near(upper, c).max() if len(near(upper, c)) else np.nan for c in xs])
    bottom = np.array([near(lower, c).min() if len(near(lower, c)) else np.nan for c in xs])
    ok = ~np.isnan(top + bottom)
    top, bottom = (np.interp(xs, xs[ok], t[ok]) for t in (top, bottom))
    print('lip gap mm: middle %.2f, widest %.2f' % ((bottom - top)[20] * 1000, (bottom - top).max() * 1000))
    k = np.ones(5) / 5
    smooth = lambda t: np.convolve(np.pad(t, 2, mode='edge'), k, 'valid')
    gap, seam = smooth((np.maximum(bottom - top, 0) + 0.0005) * np.clip((1 - np.abs(xs) / half) / 0.2, 0, 1)), smooth((top + bottom) / 2)
    u = x[:, 0] - mid[0]
    dist = x[:, 1] - np.interp(u, xs, seam)
    near_mouth = skin & (np.abs(u) < half) & (np.abs(dist) < 0.02) & (x[:, 2] < mid[2] + 0.02)
    side = np.where(upper, -1, np.where(lower, 1, np.sign(dist)))
    x[near_mouth, 1] -= (side * np.interp(u, xs, gap) / 2 * np.exp(-((dist / 0.0045) ** 2)))[near_mouth]
    border = np.unique(T[(lips[T].any(1)) & ~(lips[T].all(1))])
    border = border[lips[border] & (normals(v)[border, 2] < -0.2)]
    away = np.full(len(x), 0.0)
    idx = np.flatnonzero(lips & near_mouth)
    away[idx] = np.min(np.linalg.norm(x[idx, None] - x[border][None], axis=2), 1)
    lift = np.clip(away / 0.0022, 0, 1)
    lift = lift * lift * (3 - 2 * lift) * np.where(upper, 0.00035, 0.0005) * np.clip((1 - np.abs(u) / half) / 0.35, 0, 1)
    return x + normals(x) * lift[:, None]


front = names.index('b_front')
v0 = d['vertices'][front]
change = shape_lips(v0) - v0
shaped = []
for v in d['vertices']:
    r, _ = align(v0[face], v[face])
    shaped.append(v + change @ r.T)
shaped = np.stack(shaped)
np.savez('work/grey/shaped.npz', **{**d, 'vertices': shaped})

raw = open('refs/reference_splat.ply', 'rb').read()
end = raw.index(b'end_header\n') + 11
head = raw[:end].decode().split('\n')
props = [l.split()[2] for l in head if l.startswith('property')]
assert all(l.split()[1] == 'float' for l in head if l.startswith('property'))
p = np.frombuffer(raw[end:], '<f4').reshape(-1, len(props))
c = {n: p[:, i] for i, n in enumerate(props)}
xyz = np.stack([c['x'], c['y'], c['z']], 1).astype(float)
opacity = 1 / (1 + np.exp(-c['opacity']))
rgb = np.stack([c[f'f_dc_{i}'] for i in range(3)], 1) * 0.28209479 + 0.5
radius = np.exp(np.sort(np.stack([c[f'scale_{i}'] for i in range(3)], 1), 1)[:, 1])
metres = np.exp(float(fit['log_orbit'])) / 7.4599
cam = xyz * [1, -1, -1] + [0, 0, 7.4599]
r, t = align(d['vertices'][front][face], d['vertices'][names.index('a_s11')][face])
pts = (cam * metres) @ r.T + t
VOXEL = 0.003
sizes = np.sort(np.exp(np.stack([c[f'scale_{i}'] for i in range(3)], 1)), 1) * metres
origin = pts.min(0) - 0.02
cell = np.round((pts - origin) / VOXEL).astype(int)
shape = cell.max(0) + 8
flat = np.ravel_multi_index(cell.T, shape)
from scipy.ndimage import gaussian_filter


def grid(w):
    return gaussian_filter(np.bincount(flat, w, np.prod(shape)).reshape(shape), 0.8)


cover = opacity * np.minimum(2 * np.pi * sizes[:, 1] * sizes[:, 2] / VOXEL**2, 4)
depth = grid(cover)
solid = np.stack(np.nonzero(depth > 0.35), 1)
color = np.stack([grid(cover * rgb[:, i].clip(0, 1)) for i in range(3)], -1)[tuple(solid.T)] / depth[tuple(solid.T)][:, None]
at = solid * VOXEL + origin
lum = color @ [0.2126, 0.7152, 0.0722]
from scipy.spatial import cKDTree

v = shaped[names.index('a_s11')]
dist, near = cKDTree(v[skin]).query(at)
outside = ((at - v[skin][near]) * normals(v)[skin][near]).sum(1)
hair = (lum < 0.3) & (outside > 0.003)
from scipy.ndimage import label

filled = np.zeros(shape, bool)
filled[tuple(solid[hair].T)] = True
part = label(filled, np.ones((3, 3, 3)))[0]
count = np.bincount(part.ravel())
hair &= count[part[tuple(solid.T)]] > 400
print(
    'solid cells',
    len(at),
    'hair',
    hair.sum(),
)
ref = cv2.imread('refs/target.png')[:, :, ::-1] / 255.0
lin = np.where(ref <= 0.04045, ref / 12.92, ((ref + 0.055) / 1.055) ** 2.4)
np.savez(
    'work/light_scene.npz',
    vertices=v,
    quads=Q,
    K=d['K'][names.index('a_s11')],
    eyes=d['eyes'],
    lips=(upper | lower) & skin,
    brows=grp('left_brow_region') | grp('right_brow_region'),
    orbital=grp('left_orbital_region') | grp('right_orbital_region'),
    face=face,
    skin=skin,
    hair=at[hair],
    hair_r=np.full(hair.sum(), VOXEL * 0.75),
    linear=lin.astype(np.float32),
)
