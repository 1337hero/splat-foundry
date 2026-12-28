"""Shading error by face region for renders in s11's camera. usage: light_compare.py <render.npy>..."""

import sys, numpy as np, cv2

R = 352
d = np.load('work/light_scene.npz')
mask = np.load('work/skin_mask.npy')
v, (f, cx, cy) = d['vertices'], d['K']
p = (v[:, :2] / v[:, 2:] * f + [cx, cy]) * R / 1408
ref = cv2.resize(d['linear'], (R, R), interpolation=cv2.INTER_AREA)
Y = np.array([0.2126, 0.7152, 0.0722])
ys, xs = np.nonzero(mask)
chin = p[d['face'], 1].max()
mid = np.median(p[d['lips'], 0])
eye = p[d['eyes'], 1].mean()
lip = p[d['lips'], 1].mean()
half = 45
regions = dict(
    forehead=ys < eye - 8,
    nose=(ys > eye) & (ys < lip - 12) & (abs(xs - mid) < 14),
    cheek_L=(ys > eye) & (ys < lip) & (xs < mid - 14),
    cheek_R=(ys > eye) & (ys < lip) & (xs > mid + 14),
    chin=(ys > lip) & (ys < chin - 4) & (abs(xs - mid) < 25),
    jaw=(ys > lip) & (ys < chin) & (abs(xs - mid) >= 25),
    neck_mid=(ys > chin) & (abs(xs - mid) < 22),
    neck_side=(ys > chin) & (abs(xs - mid) >= 22),
)
face = ys < chin
for path in sys.argv[1:]:
    m = cv2.resize(np.load(path)[..., :3], (R, R), interpolation=cv2.INTER_AREA)[mask] @ Y
    t = ref[mask] @ Y
    e = np.log2(m / t)
    e -= np.median(e[face])
    print(
        f"{path.split('/')[-1][:-4]:9s} face rms {100 * np.sqrt((e[face] ** 2).mean()) * 0.693:.1f}% |",
        ' '.join(f'{n} {100 * (2 ** e[k].mean() - 1):+.0f}/{100 * (2 ** e[k].std() - 1):.0f}' for n, k in regions.items()),
    )
