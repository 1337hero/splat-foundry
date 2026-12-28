"""Rendered views -> uint8 sRGB (premultiplied) + alpha, and exact starting points from her geometry. -> work/splat/data.npz"""

import json, numpy as np, OpenEXR
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

SCALE, FACE = 3.35, np.array([0, 0.52, 0.15])
flip = np.array([1, -1, -1])
L = np.load('work/light_scene.npz')
face = L['vertices'][L['face']].mean(0) * flip
place = lambda p: (p - face) * SCALE + FACE
cams = json.load(open('work/splat/cameras.json'))
have = [i for i in range(len(cams)) if Path(f'work/splat/views/v_{i:03d}.exr').exists()]


def load(i):
    r = OpenEXR.File(f'work/splat/views/v_{i:03d}.exr').channels()['RGBA'].pixels.astype(np.float32)
    a = r[..., 3:].clip(0, 1)
    x = np.clip(r[..., :3] / np.maximum(a, 1e-4), 0, 1)
    x = np.where(x < 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)
    return (np.concatenate([x * a, a], 2) * 255 + 0.5).astype(np.uint8)


images = np.stack(list(ThreadPoolExecutor(8).map(load, have)))
view, K = [], []
for i in have:
    m = np.array(cams[i]['c2w'])
    R = m[:3, :3] * [1, -1, -1]
    v = np.eye(4)
    v[:3, :3] = R.T
    v[:3, 3] = -R.T @ place(m[:3, 3])
    view.append(v)
    s = images.shape[1]
    K.append([[cams[i]['f'], 0, s / 2], [0, cams[i]['f'], s / 2], [0, 0, 1]])
rng = np.random.default_rng(0)
sub, body, hair = np.load('work/tex/sub.npz'), np.load('work/body/body.npz'), np.load('work/hair/strands.npz')
pts, axis, size, color = [], [], [], []


def add(p, c, n, r):
    p = p[rng.choice(len(p), min(n, len(p)), replace=False)]
    pts.append(place(p * flip))
    axis.append(np.tile([1.0, 0, 0], (len(p), 1)))
    size.append(np.full((len(p), 2), r))
    color.append(np.tile(c, (len(p), 1)))


add(body['neck'], (0.72, 0.56, 0.46), 90000, 0.006)
add(body['v'][body['cloth'] > 0.5], (0.5, 0.5, 0.52), 50000, 0.009)
add(body['v'][body['cloth'] <= 0.5], (0.72, 0.56, 0.46), 40000, 0.009)
[add(sub[e + '_v'], (0.5, 0.5, 0.45), 6000, 0.003) for e in ('left_eye', 'right_eye')]
h = hair['p'][:, :, :]
step = 5
seg = h[:, step::step] - h[:, :-step:step]
mid = (h[:, step::step] + h[:, :-step:step]) / 2
seg, mid = seg.reshape(-1, 3), mid.reshape(-1, 3)
k = rng.choice(len(mid), min(420000, len(mid)), replace=False)
l = np.linalg.norm(seg[k], axis=1)
pts.append(place(mid[k] * flip))
axis.append(seg[k] * flip / np.maximum(l, 1e-9)[:, None])
size.append(np.stack([l * SCALE * 0.35, np.full(len(k), 0.0012)], 1))
color.append(np.tile((0.17, 0.14, 0.125), (len(k), 1)))
np.savez(
    'work/splat/data.npz',
    images=images,
    view=np.array(view, np.float32),
    K=np.array(K, np.float32),
    holdout=np.array([cams[i]['holdout'] for i in have]),
    face_view=np.array([cams[i]['kind'] == 'face' for i in have]),
    pts=np.concatenate(pts).astype(np.float32),
    axis=np.concatenate(axis).astype(np.float32),
    size=np.concatenate(size).astype(np.float32),
    color=np.concatenate(color).astype(np.float32),
)
print(len(have), 'views', images.shape, 'points', sum(map(len, pts)))
