"""Even out blotches: blur skin tone over the surface, and fabric that s11 cannot see. Edits work/body/paint.npz"""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

b = np.load('work/body/body.npz')
p = dict(np.load('work/body/paint.npz'))
hv = np.load('work/tex/sub.npz')['skin_v']
bare = b['cloth'] < 0.1
low = p['low'] > 0.02
cell = 0.004


def blur(pts, val, at, sigma):
    lo = np.minimum(pts.min(0), at.min(0)) - 0.02
    shape = ((np.maximum(pts.max(0), at.max(0)) + 0.02 - lo) / cell).astype(int) + 2
    ix = tuple(((pts - lo) / cell + 0.5).astype(int).T)
    w = np.zeros(shape)
    np.add.at(w, ix, 1.0)
    hold = (w > 0).astype(float)
    den = gaussian_filter(hold, sigma / cell)
    q = ((at - lo) / cell).T
    out = []
    for c in range(3):
        a = np.zeros(shape)
        np.add.at(a, ix, np.log(val[:, c]))
        a = np.where(w > 0, a / np.maximum(w, 1), 0)
        out.append(map_coordinates(gaussian_filter(a, sigma / cell), q, order=1) / np.maximum(map_coordinates(den, q, order=1), 1e-6))
    return np.exp(np.stack(out, 1))


pts = np.concatenate([b['v'][bare], hv[low]])
val = np.concatenate([p['tone'][bare], p['neck'][low]])
soft = blur(pts, val, pts, 0.014)
n = bare.sum()
p['tone'][bare] = soft[:n]
p['neck'][low] = soft[n:]
cloth = b['cloth'] > 0.5
mid = np.median(p['dye'][cloth], 0)
unseen = np.clip((b['v'][:, 2] - np.median(hv[:, 2])) / 0.03, 0, 1)[:, None]
low_front = np.clip((b['v'][:, 1] - 0.215) / 0.02, 0, 1)[:, None]
k = np.maximum(unseen, low_front) * (b['cloth'][:, None] > 0.05)
p['dye'] = p['dye'] * (1 - k) + mid * (1 - 0.3 * b['seam'][:, None]) * k
np.savez('work/body/paint.npz', **p)
print('smoothed', n, low.sum(), 'cloth', mid.round(3))
