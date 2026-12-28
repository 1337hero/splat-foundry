"""What every hair script shares: photo masks, the flow of hair in the photo, the reference hair field, and strand tracing."""

import numpy as np, cv2
from scipy.ndimage import gaussian_filter, distance_transform_edt
from scipy.spatial import cKDTree

rng = np.random.default_rng(7)
N = 1408
STEP, PTS = 0.002, 40
F = np.load('work/hair/field.npz')
L = np.load('work/light_scene.npz')
f, cx, cy = L['K']
org, V, depth, direction, conf, color = (F[k] for k in ('org', 'V', 'depth', 'direction', 'conf', 'color'))
shape = np.array(depth.shape)
sub = np.load('work/tex/sub.npz')
hv, hq = sub['skin_v'].astype(np.float64), sub['skin_q']
fn = np.cross(hv[hq[:, 2]] - hv[hq[:, 0]], hv[hq[:, 3]] - hv[hq[:, 1]])
hn = np.zeros_like(hv)
for c in range(4):
    np.add.at(hn, hq[:, c], fn)
hn /= np.linalg.norm(hn, axis=1, keepdims=True) + 1e-12
hn *= np.sign(np.median(((hv - hv.mean(0)) * hn).sum(1)))
tree = cKDTree(hv)


def above(x):
    _, i = tree.query(x, workers=-1)
    return ((x - hv[i]) * hn[i]).sum(1), i


proj = lambda x: x[:, :2] / x[:, 2:] * f + [cx, cy]


def cell(x):
    return np.clip(np.round((x - org) / V).astype(int), 0, shape - 1)


srgb = cv2.imread('refs/target.png').astype(np.float32)[..., ::-1] / 255
lum = srgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
crop = lambda p: (np.array(p) / 2 + [480, 200]).round().astype(np.int32)
skin = np.zeros((N, N), np.uint8)
cv2.fillPoly(
    skin,
    [
        crop(
            [
                (590, 80),
                (690, 105),
                (780, 185),
                (840, 290),
                (862, 400),
                (875, 520),
                (890, 640),
                (900, 740),
                (850, 790),
                (835, 880),
                (800, 970),
                (770, 1060),
                (740, 1250),
                (640, 1500),
                (380, 1500),
                (210, 1240),
                (150, 1010),
                (85, 880),
                (118, 800),
                (112, 680),
                (90, 560),
                (108, 480),
                (135, 420),
                (200, 375),
                (330, 270),
                (450, 180),
                (530, 90),
            ]
        )
    ],
    1,
)
bangs = np.zeros((N, N), np.uint8)
cv2.fillPoly(
    bangs, [crop([(88, 480), (122, 405), (225, 392), (330, 345), (430, 290), (520, 200), (560, 120), (560, 60), (450, 60), (100, 300)])], 1
)
skin[(bangs > 0) & (lum < 0.36)] = 0
hair = (lum < 0.37) & (skin == 0)
hair[1310:] = False
hair = cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2)))
n, lab, st, _ = cv2.connectedComponentsWithStats(hair)
hair = np.isin(lab, np.flatnonzero(st[:, 4] > 250)[1:] if st[0, 4] > 250 else np.flatnonzero(st[:, 4] > 250))
dark = cv2.GaussianBlur(lum, (0, 0), 1.0)
gx, gy = cv2.Sobel(dark, cv2.CV_32F, 1, 0), cv2.Sobel(dark, cv2.CV_32F, 0, 1)
J = [cv2.GaussianBlur(x, (0, 0), 2.4) for x in (gx * gx, gy * gy, gx * gy)]
theta = 0.5 * np.arctan2(2 * J[2], J[0] - J[1]) + np.pi / 2
coh = np.sqrt((J[0] - J[1]) ** 2 + 4 * J[2] ** 2) / (J[0] + J[1] + 1e-7)
flow = np.stack([np.cos(theta), np.sin(theta)], -1)
on = np.argwhere(depth > 0.3)
X = on * V + org
clum = color[tuple(on.T)] @ [0.2126, 0.7152, 0.0722]
out, _ = above(X)
px = proj(X)
inside = (px >= 0).all(1) & (px < N).all(1)
B = 8
z = np.full((N // B, N // B), 9.0)
q = (px / B).astype(int)
sel = inside & (clum < 0.3)
np.minimum.at(z, (q[sel, 1], q[sel, 0]), X[sel, 2])
hm = cv2.resize(hair.astype(np.uint8), (N // B, N // B), interpolation=cv2.INTER_AREA) > 0
good = (z < 9) & hm
idx = distance_transform_edt(~good, return_distances=False, return_indices=True)
zf = z[tuple(idx)]
zf = np.minimum(zf, cv2.medianBlur(zf.astype(np.float32), 5) + 0.006)
zf = cv2.resize(gaussian_filter(zf, 1.4).astype(np.float32), (N, N), interpolation=cv2.INTER_CUBIC)
zx, zy = cv2.Sobel(zf, cv2.CV_32F, 1, 0, scale=0.125), cv2.Sobel(zf, cv2.CV_32F, 0, 1, scale=0.125)
top = hv[hv[:, 1].argmin()]
part_x = lambda zz: (765 - cx) / f * zz
reach, nearest = distance_transform_edt(depth < 0.2, return_indices=True)
reach = reach * V
direction = direction[tuple(nearest)]
front_face = np.percentile(hv[:, 2], 1)


def on_face(x):
    p = np.clip(proj(x).astype(int), 0, N - 1)
    return (skin[p[:, 1], p[:, 0]] > 0) & (x[:, 2] < front_face + 0.075) & (proj(x)[:, 1] < 790)


def field(x, prev):
    c = tuple(cell(x).T)
    d = direction[c].astype(np.float64)
    p = proj(x)
    ip = np.clip(p.astype(int), 0, N - 1)
    u = flow[ip[:, 1], ip[:, 0]]
    dz = zx[ip[:, 1], ip[:, 0]] * u[:, 0] + zy[ip[:, 1], ip[:, 0]] * u[:, 1]
    s = x[:, 2] / f
    lift = np.stack([u[:, 0] * s, u[:, 1] * s, np.clip(dz, -0.7 * s, 0.7 * s)], 1)
    lift /= np.linalg.norm(lift, axis=1, keepdims=True)
    front = hair[ip[:, 1], ip[:, 0]] & (x[:, 2] < zf[ip[:, 1], ip[:, 0]] + 0.014) & (coh[ip[:, 1], ip[:, 0]] > 0.35)
    d = np.where(front[:, None], lift, d)
    d *= np.sign((d * prev).sum(1) + 1e-9)[:, None]
    return d, depth[c], front


def trace(x0, d0, steps, up, grace=0):
    x, d, alive = x0.copy(), d0.copy(), np.ones(len(x0), bool)
    path = [x.copy()]
    length = np.zeros(len(x), int)
    lost = np.zeros(len(x))
    side = np.sign(x0[:, 0] - part_x(x0[:, 2]))
    for k in range(steps):
        t, rho, front = field(x, d)
        w = np.where(front, 0.45, 0.3)[:, None] * np.clip((t * d).sum(1), 0, 1)[:, None]
        d = d * (1 - w) + t * w
        if not up:
            d[:, 1] += 0.02
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        y = x + d * STEP
        h, i = above(y)
        push = np.clip(0.0018 - h, 0, 0.01)
        y += hn[i] * push[:, None]
        lost = np.where((rho < 0.12) & ~front, lost + 1, 0)
        stop = (lost > (4 if up else 7)) & (k >= grace)
        stop |= ((reach[tuple(cell(y).T)] > (0.02 if up else 0.012)) & (k >= grace)) | (on_face(y) & ~on_face(x0) & (k > 2))
        if up:
            stop |= (h < 0.0025) | ((np.sign(y[:, 0] - part_x(y[:, 2])) != side) & (y[:, 1] < top[1] + 0.05)) | ((d[:, 1] > 0.25) & (k > 3))
        alive &= ~stop
        x = np.where(alive[:, None], y, x)
        length += alive
        path.append(x.copy())
        if not alive.any():
            break
    return np.stack(path, 1), length
