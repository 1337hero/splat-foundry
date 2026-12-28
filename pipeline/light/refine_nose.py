"""Refine the nose from shading under the recovered light. Writes work/detail.npz (offsets along the normal, metres)."""

import numpy as np, cv2, jax, jax.numpy as jnp, optax
from gnm.shape import gnm_numpy

d = np.load('work/light_scene.npz')
v = d['vertices'].astype(np.float64)
f, cx, cy = d['K']
Q = d['quads']
T = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
g = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
grp = lambda n: np.asarray(g.vertex_group_mask(n)).astype(bool)


def normals(x, xp=np):
    n = xp.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]])
    out = xp.zeros_like(x)
    if xp is np:
        for c in range(3):
            np.add.at(out, T[:, c], n)
    else:
        for c in range(3):
            out = out.at[T[:, c]].add(n)
    return out / (xp.linalg.norm(out, axis=1, keepdims=True) + 1e-12)


p = v[:, :2] / v[:, 2:] * f + [cx, cy]
n0 = normals(v)
toward = -(n0 * v).sum(1) / np.linalg.norm(v, axis=1)
if (toward[d['face']] > 0).mean() < 0.5:
    T = T[:, ::-1]
    n0 = -n0
    toward = -toward
render = np.load('work/skin/full.npy')[..., 0]
photo = d['linear'][..., 0]
sample = lambda im, s: cv2.remap(
    cv2.GaussianBlur(im.astype(np.float32), (0, 0), s),
    p[:, 0].astype(np.float32)[:, None],
    p[:, 1].astype(np.float32)[:, None],
    cv2.INTER_LINEAR,
)[:, 0]
R, P = sample(render, 2.5), sample(photo, 2.5)
mask = cv2.resize(np.load('work/skin_mask.npy').astype(np.uint8), (1408, 1408), interpolation=cv2.INTER_NEAREST)
seen = (sample(mask, 1) > 0.95) & d['face'] & (toward > 0.25)


def sh(n, xp=np):
    x, y, z = n.T
    return xp.stack(
        [
            xp.ones_like(x),
            x,
            y,
            z,
            x * y,
            y * z,
            x * z,
            x * x - y * y,
            3 * z * z - 1,
            x**3,
            y**3,
            z**3,
            x * x * y,
            y * y * z,
            z * z * x,
            x * x * z,
            y * y * x,
            z * z * y,
        ],
        1,
    )


coef = np.linalg.lstsq(sh(n0[seen]), R[seen], rcond=None)[0]
print('light model error %.1f%%' % (100 * np.std(sh(n0[seen]) @ coef / R[seen])))
nose = grp('nose_region') & (toward > 0.15)
mid = v[nose, 0].mean()
tip = v[nose][:, 1]
lo, hi = tip.min(), tip.max()
ring = np.zeros(len(v))
ring[grp('nose_region')] = 1
E = np.unique(np.sort(np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]]), 1), axis=0)
deg = np.bincount(E.ravel(), minlength=len(v))[:, None]


def average(x):
    y = np.zeros_like(x)
    np.add.at(y, E[:, 0], x[E[:, 1]])
    np.add.at(y, E[:, 1], x[E[:, 0]])
    return y / np.maximum(deg[:, 0], 1)


region = ring.copy()
for _ in range(6):
    region = np.maximum(region, average(region))
region = region * (d['skin']) * ~(d['eyes'] | d['lips'])
for _ in range(4):
    region = np.minimum(region, average(region))
use = (region > 0.3) & (toward > 0.2) & d['skin'] & (P > 0.05) & (P > 0.35 * np.median(P[seen]))
gain = np.median(P[seen] / R[seen])
want = np.log(P / (gain * R + 1e-9))
print('use', use.sum(), 'nose bias before %+.1f%% spread %.1f%%' % (-100 * want[use].mean(), 100 * want[use].std()))
base = sh(n0) @ coef
jv, jn, jr, jc = map(jnp.asarray, (v, n0, region, coef))


def moved(h):
    return jv + jn * (h * jr * 1e-3)[:, None]


def predict(h):
    return jnp.log(jnp.maximum(sh(normals(moved(h), jnp), jnp) @ jc, 1e-3) / jnp.maximum(base, 1e-3))


idx = jnp.asarray(np.flatnonzero(use))


def loss(h):
    e = (predict(h) - want)[idx]
    lap = h - (jnp.zeros_like(h).at[E[:, 0]].add(h[E[:, 1]]).at[E[:, 1]].add(h[E[:, 0]])) / deg[:, 0].clip(1)
    return (
        (e**2 / (1 + (e / 0.25) ** 2)).mean()
        + 6 * (lap**2).mean() * len(h) / len(idx) / 6
        + 4e-3 * (h**2).sum() / len(idx)
        + 1.0 * jnp.maximum(jnp.abs(h) - 1.5, 0).mean()
    )


opt = optax.adam(0.02)
h = jnp.zeros(len(v))
s = opt.init(h)


@jax.jit
def run(h, s):
    return jax.lax.scan(
        lambda c, _: (lambda l, gr: (lambda u, st: ((optax.apply_updates(c[0], u), st), l))(*opt.update(gr, c[1])))(
            *jax.value_and_grad(loss)(c[0])
        ),
        (h, s),
        None,
        1000,
    )


(h, s), hist = run(h, s)
off = np.asarray(h) * region * 1e-3
e = np.asarray(predict(h)) - want
print('loss %.5f -> %.5f; nose spread now %.1f%%; max move %.2f mm' % (hist[0], hist[-1], 100 * e[use].std(), np.abs(off).max() * 1000))
np.savez('work/detail.npz', offset=off, normal=n0)
new = v + n0 * off[:, None]
np.save('work/vertices_detail.npy', new)
