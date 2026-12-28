"""One full head of hair: roots over the whole scalp, combed off the part, hanging over head and body, held to s11's outline. -> work/hair/groom.npz"""

import sys, numpy as np, cv2
from scipy.ndimage import gaussian_filter1d, distance_transform_edt
from scipy.spatial import cKDTree

from hair_common import N, PTS, f, hair, hn, hq, hv, part_x, proj, srgb

COUNT = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
rng = np.random.default_rng(11)
t = np.linspace(0, 1, PTS)
CX, CZ = 0.012, 1.578
az = np.degrees(np.abs(np.arctan2(hv[:, 0] - CX, -(hv[:, 2] - CZ))))
line_y = np.interp(
    az,
    [0, 25, 45, 60, 72, 79, 85, 90, 104, 112, 130, 180],
    [-0.150, -0.151, -0.135, -0.114, -0.10, -0.072, -0.074, -0.106, -0.103, -0.062, -0.034, -0.018],
)
scalp = hv[:, 1] < line_y
B = np.load('work/body/body.npz')
bv, bq = B['v'].astype(float), B['q']
fb = np.cross(bv[bq[:, 2]] - bv[bq[:, 0]], bv[bq[:, 3]] - bv[bq[:, 1]])
bn = np.zeros_like(bv)
[np.add.at(bn, bq[:, c], fb) for c in range(4)]
bn /= np.linalg.norm(bn, axis=1, keepdims=True) + 1e-12
bn *= -np.sign(np.median(bn[(np.abs(bv[:, 0] - CX) < 0.03) & (bv[:, 2] < 1.56)][:, 2]))
upper = hv[:, 1] < 0.045
W = np.concatenate([hv[upper], bv])
WN = np.concatenate([hn[upper], bn])
world = cKDTree(W)
is_head = np.r_[np.ones(upper.sum(), bool), np.zeros(len(bv), bool)]


def touch(x):
    _, i = world.query(x, k=4, workers=-1)
    n = WN[i].mean(1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    return ((x - W[i].mean(1)) * n).sum(1), n, is_head[i[:, 0]]


tri = hq[scalp[hq].all(1)]
area = np.linalg.norm(np.cross(hv[tri[:, 2]] - hv[tri[:, 0]], hv[tri[:, 3]] - hv[tri[:, 1]]), axis=1)
mc = hv[tri].mean(1)
zc = np.clip(mc[:, 2], 1.46, 1.598)
near_part = np.hypot(mc[:, 0] - part_x(zc), mc[:, 2] - zc) + np.where(mc[:, 1] > -0.13, 9, 0)
area = area * (1 + 2.5 * np.exp(-near_part / 0.018))
k = rng.choice(len(tri), COUNT, p=area / area.sum())
a, b = rng.random((2, COUNT, 1))
c = hv[tri[k]]
root = (c[:, 0] * (1 - a) + c[:, 1] * a) * (1 - b) + (c[:, 3] * (1 - a) + c[:, 2] * a) * b
front_z = hv[scalp & (np.abs(hv[:, 0] - part_x(hv[:, 2])) < 0.006)][:, 2].min()
crown_z = 1.598
print('scalp quads', len(tri), 'part from z', front_z.round(3), 'to', crown_z)
raz = np.degrees(np.abs(np.arctan2(root[:, 0] - CX, -(root[:, 2] - CZ))))
ahead = (raz + rng.normal(0, 14, COUNT)) < 98
layer = 0.12 + 0.88 * rng.beta(1.7, 1.1, COUNT)
side0 = np.where(root[:, 0] > part_x(root[:, 2]) + rng.normal(0, 0.0035, COUNT), 1.0, -1.0)
high = np.clip((-root[:, 1] - 0.10) / 0.07, 0, 1)
rise = 0.22 + 0.85 * high
volume = np.where(ahead, 0.030, 0.0245) + 0.004 * high * np.clip((1.57 - root[:, 2]) / 0.04, 0, 1)
hem = np.where(ahead, 0.20, 0.215) + rng.normal(0, 0.012, COUNT) - 0.12 * rng.beta(1, 2.4, COUNT)
short = rng.random(COUNT) < np.where(ahead, 0.38, 0.2)
hem[short] = rng.uniform(-0.03, 0.17, short.sum())


def comb(x):
    z = np.clip(x[:, 2], front_z, crown_z)
    off = np.stack([x[:, 0] - part_x(z), np.zeros(len(x)), x[:, 2] - z], 1)
    r = np.linalg.norm(off, axis=1)
    same = np.abs(off[:, 0]) < 0.004
    off[same, 0] = side0[act][same] * 0.004
    off /= np.linalg.norm(off, axis=1, keepdims=True)
    behind = np.clip((x[:, 2] - crown_z) / 0.03, 0, 1)
    w = (0.25 + 1.2 * np.exp(-r / 0.035)) * (1 - behind) + 1.3 * np.exp(-r / 0.03) * behind
    return off * w[:, None] + np.array([0, 1.0, 0])


_, n, _ = touch(root)
act = np.arange(COUNT)
x = root + n * 0.0004
d = comb(x)
d -= n * (d * n).sum(1)[:, None]
d /= np.linalg.norm(d, axis=1, keepdims=True)
d += n * (0.45 + 0.6 * high[:, None])
d /= np.linalg.norm(d, axis=1, keepdims=True)
path = np.repeat(x[:, None], 191, 1)
size = np.zeros(COUNT, int)
H = 0.003
for s in range(190):
    y = x + d * H
    h, n, head = touch(y)
    gone = s * H
    want = volume[act] * (1 - np.exp(-rise[act] * gone / volume[act])) * layer[act] + 0.0010
    goal = comb(y)
    glide = ~head & (h < 0.025)
    goal[glide] = [0, 1, 0]
    flat = np.clip(-n[glide, 1] * 1.6 - 0.25, 0, 1)
    goal[glide, 2] += np.where(ahead[act][glide], -0.9, 0.9) * flat
    lean = ~ahead[act] & (y[:, 1] > -0.05)
    goal[lean, 0] -= np.clip((y[lean, 0] - CX) * 3.5, -0.35, 0.35) * (np.abs(y[lean, 0] - CX) > 0.02)
    goal[head & ~ahead[act], 2] += 0.25
    tight = np.clip(1.4 - h / 0.022, 0, 1)[:, None]
    goal -= n * np.minimum((goal * n).sum(1), 0)[:, None] * tight
    goal -= n * np.maximum((goal * n).sum(1), 0)[:, None] * tight * head[:, None]
    goal /= np.linalg.norm(goal, axis=1, keepdims=True) + 1e-9
    hang = ~head & ~ahead[act] & (h > 0.012) & (h < 0.08)
    goal[hang] -= n[hang] * 0.2
    goal /= np.linalg.norm(goal, axis=1, keepdims=True)
    d = d * 0.80 + goal * 0.20
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    on = head & (y[:, 1] < -0.055)
    floor = np.where(head, want, 0.0015 + 0.006 * layer[act])
    fix = np.where(on & (h < 0.04), np.clip(want - h, -0.0012, 0.0028), np.clip(floor - h, 0, 0.004))
    y += n * fix[:, None]
    x = y
    path[act, s + 1 :] = x[:, None]
    size[act] = s + 1
    live = x[:, 1] < hem[act]
    act, x, d = act[live], x[live], d[live]
    if not len(act):
        break


def resample(s):
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]
    q = np.linspace(0, l[-1], PTS)
    return np.stack([np.interp(q, l, s[:, i]) for i in range(3)], 1)


keep = size > 8
S = np.stack([resample(path[i, : size[i] + 1]) for i in np.flatnonzero(keep)])
root, ahead, layer = root[keep], ahead[keep], layer[keep]
length = np.linalg.norm(np.diff(S, axis=1), axis=2).sum(1)
print('strands', len(S), 'length cm', (np.percentile(length, [5, 50, 95]) * 100).round(1))
G = 2600
g = rng.choice(len(S), G, replace=False)
sign = np.concatenate([S[:, 0], S[:, 14], S[:, 28] * 0.7], 1)
_, lock = cKDTree(sign[g]).query(sign, workers=-1)
curve = gaussian_filter1d(rng.normal(size=(G, PTS, 3)), 5, axis=1, mode='nearest')
curve /= curve.std()
S += curve[lock] * (0.0042 * t**1.2)[None, :, None]
centre = np.zeros((G, PTS, 3))
np.add.at(centre, lock, S)
centre /= np.maximum(np.bincount(lock, minlength=G), 1)[:, None, None]
S += (centre[lock] - S) * (rng.uniform(0.25, 0.75, len(S))[:, None] * np.clip((t - 0.2) / 0.8, 0, 1)[None])[..., None]
own = gaussian_filter1d(rng.normal(size=S.shape), 6, axis=1, mode='nearest')
own /= own.std()
S += own * (0.0003 + 0.0012 * t)[None, :, None]
fly = rng.random(len(S)) < 0.02
S[fly] += own[fly] * (0.004 * t)[None, :, None]
back = np.median(srgb[40:300, 40:250].reshape(-1, 3), 0)
empty = np.abs(cv2.GaussianBlur(srgb, (0, 0), 1.0) - back).max(2) < 0.085
empty[930:] = False
tidy = cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9))) > 0
tidy[1290:] = True
far, near = distance_transform_edt(~tidy, return_indices=True)
hz = hv[hv[:, 2] < np.median(hv[:, 2]) + 0.03]
grid = np.stack(np.meshgrid(np.arange(0, N, 8), np.arange(0, N, 8)), -1).reshape(-1, 2).astype(float)
_, j = cKDTree(proj(hz)).query(grid, k=4)
headz = cv2.resize(hz[j, 2].min(1).reshape(N // 8, N // 8).astype(np.float32), (N, N))
for turn in range(5):
    q = S.reshape(-1, 3)
    p = proj(q)
    ip = np.clip(p.astype(int), 0, N - 1)
    r, c = ip[:, 1], ip[:, 0]
    bad = (far[r, c] > 1) & (empty[r, c] | (q[:, 2] < headz[r, c] + 0.012))
    aim = (
        np.stack([near[1][r, c], near[0][r, c]], 1)
        + (np.stack([near[1][r, c], near[0][r, c]], 1) - p)
        / np.maximum(far[r, c], 1)[:, None]
        * np.repeat(rng.uniform(1, 16, len(S)), PTS)[:, None]
    )
    move = np.zeros_like(q)
    move[bad, :2] = ((aim - p) * q[:, 2:] / f)[bad]
    move = gaussian_filter1d(move.reshape(S.shape), 1.6, axis=1, mode='nearest')
    move[:, 0] = 0
    S = S + move * np.minimum(1, t * 8)[None, :, None]
    h, n, _ = touch(S.reshape(-1, 3))
    S = (S.reshape(-1, 3) + n * np.clip(0.0008 - h, 0, 0.02)[:, None]).reshape(S.shape)
    S[:, 1:-1] = S[:, 1:-1] * 0.6 + (S[:, 2:] + S[:, :-2]) * 0.2
    print('outside photo hair', bad.mean().round(4))
shade = rng.normal(0, 0.27, G)[lock] + rng.normal(0, 0.12, len(S))
np.savez(
    'work/hair/groom.npz',
    p=S.astype(np.float32),
    shade=shade.astype(np.float32),
    ahead=ahead,
    root=root,
    under=np.clip((line_y - hv[:, 1]) / 0.016, 0, 1).astype(np.float32),
)
print('nan', np.isnan(S).sum())
