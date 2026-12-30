"""Refine the fitted bust, drape a tank top over it and cut it clean. work/body/fit.npz -> work/body/body.npz"""

import numpy as np, cv2
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.sparse import coo_matrix, diags

D = np.load('work/body/fit.npz')
L = np.load('work/light_scene.npz')
f, cx, cy = L['K']
sub = np.load('work/tex/sub.npz')
hv, hq = sub['skin_v'].astype(float), sub['skin_q']
v, q, arm = D['v'].astype(float), D['q'], D['arm'].astype(float)
AX, AZ, BOTTOM = 0.008, 1.612, 0.335


def edges(q):
    e = np.concatenate([q[:, [i, (i + 1) % 4]] for i in range(4)])
    s = np.sort(e, 1)
    u, inv, c = np.unique(s, axis=0, return_inverse=True, return_counts=True)
    return u, inv.ravel(), c


def lap(n, u):
    A = coo_matrix((np.ones(len(u) * 2), (np.r_[u[:, 0], u[:, 1]], np.r_[u[:, 1], u[:, 0]])), (n, n)).tocsr()
    return diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A


def refine(v, q, *attr):
    u, inv, c = edges(q)
    n, m = len(v), len(q)
    mid = n + inv.reshape(4, m).T
    cen = n + len(u) + np.arange(m)
    grow = lambda a: np.concatenate([a, a[u].mean(1), a[q].mean(1)])
    quads = np.concatenate([np.stack([q[:, i], mid[:, i], cen, mid[:, i - 1]], 1) for i in range(4)])
    return (quads, grow(v), *[grow(a) for a in attr])


def normals(v, q):
    fn = np.cross(v[q[:, 2]] - v[q[:, 0]], v[q[:, 3]] - v[q[:, 1]])
    n = np.zeros_like(v)
    [np.add.at(n, q[:, c], fn) for c in range(4)]
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    t = np.argmax(np.where(np.abs(v[:, 0] - AX) < 0.02, -v[:, 2], -9))
    return n * -np.sign(n[t, 2])


def rim(v, q):
    u, _, c = edges(q)
    b = np.zeros(len(v), bool)
    b[u[c == 1]] = True
    return b


u, _, _ = edges(q)
M = lap(len(v), u)
torso = np.clip((0.55 - arm) / 0.35, 0, 1)
hold = rim(v, q)
bust = torso * np.clip((v[:, 1] - 0.105) / 0.04, 0, 1) * (~hold)
soft = v.copy()
for _ in range(14):
    soft += (M @ soft - soft) * bust[:, None] * 0.7
n0 = normals(soft, q)
powers = [(a, b) for a in range(5) for b in range(5 - a)]
tips = []
for s_ in (-1, 1):
    c_ = np.flatnonzero((torso > 0.9) & (s_ * (soft[:, 0] - AX) > 0.03) & (soft[:, 1] > 0.17) & (soft[:, 1] < 0.31))
    tip = c_[soft[c_, 2].argmin()]
    tips.append(tip)
    rel = soft - soft[tip]
    r_ = np.linalg.norm(rel, axis=1)
    near = (r_ < 0.05) & (torso > 0.8)
    axis = n0[near].mean(0)
    axis /= np.linalg.norm(axis)
    e1 = np.cross(axis, [0, 1, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    a_, b_, w_ = rel @ e1 / 0.05, rel @ e2 / 0.05, rel @ axis
    ring = near & (r_ > 0.02)
    basis = np.stack([a_**i * b_**j for i, j in powers], 1)
    fit_ = np.linalg.lstsq(basis[ring], w_[ring], rcond=None)[0]
    blend = np.clip((0.036 - r_) / 0.016, 0, 1)
    blend = blend * blend * (3 - 2 * blend) * near
    soft += axis * ((basis @ fit_ - w_) * blend)[:, None]
for tip in tips:
    center = soft[tip].copy()
    side = np.sign(center[0] - AX)
    rel = soft - center
    medial = np.exp(-((rel[:, 0] / 0.055) ** 2 + (rel[:, 1] / 0.055) ** 2 + (rel[:, 2] / 0.045) ** 2))
    medial *= torso * (soft[:, 2] < center[2] + 0.045)
    shift = -side * 0.03 * medial
    soft[:, 0] += shift
    v[:, 0] += shift
napes = (
    np.clip((0.15 - v[:, 1]) / 0.04, 0, 1)
    * np.clip((0.15 - np.hypot(v[:, 0] - AX, v[:, 2] - AZ)) / 0.03, 0, 1)
    * np.clip((v[:, 2] - AZ + 0.02) / 0.03, 0, 1)
    * (~hold)
)
for _ in range(260):
    soft += (M @ soft - soft) * napes[:, None] * 0.8
under = np.clip((v[:, 1] - 0.13) / 0.04, 0, 1) * torso * (~hold)
cloth = soft.copy()
n = normals(soft, q)
for _ in range(500):
    cloth += (M @ cloth - cloth) * under[:, None] * 0.8
    gap = ((cloth - soft) * n).sum(1)
    cloth += n * np.clip(0.0004 - gap, 0, None)[:, None]
for _ in range(4):
    cloth += (M @ cloth - cloth) * under[:, None] * 0.5
v = cloth
print('fabric lifts off the body by up to mm', (((cloth - soft) * n).sum(1).max() * 1000).round(1))
for k in range(2):
    q, v, arm = refine(v, q, arm)
    u, _, _ = edges(q)
    M = lap(len(v), u)
    hold = rim(v, q)
    for _ in range(3):
        v += (M @ v - v) * (~hold)[:, None] * 0.5
G = 966 / 1408


def poly(p):
    p = np.array(p, float) / G
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, l[-1], 900)
    return (np.stack([gaussian_filter1d(np.interp(t, l, p[:, i]), 14, mode='nearest') for i in (0, 1)], 1) * 16).round().astype(np.int32)


outer = [
    (748, 580),
    (792, 640),
    (770, 700),
    (757, 740),
    (752, 800),
    (757, 850),
    (790, 905),
    (900, 930),
    (900, 1700),
    (60, 1700),
    (60, 930),
    (150, 905),
    (190, 850),
    (194, 800),
    (212, 760),
    (222, 730),
    (220, 690),
    (208, 645),
    (250, 580),
]
front = [
    (738, 540),
    (728, 640),
    (716, 720),
    (700, 790),
    (672, 850),
    (630, 895),
    (570, 928),
    (490, 938),
    (420, 928),
    (362, 900),
    (318, 860),
    (294, 810),
    (284, 740),
    (278, 660),
    (272, 540),
]
back = [
    (738, 540),
    (730, 640),
    (716, 700),
    (690, 755),
    (640, 795),
    (570, 815),
    (500, 820),
    (430, 815),
    (365, 795),
    (318, 755),
    (292, 700),
    (280, 640),
    (272, 540),
]
behind = [
    (748, 580),
    (792, 640),
    (770, 700),
    (757, 740),
    (752, 800),
    (757, 850),
    (762, 885),
    (900, 915),
    (900, 1700),
    (60, 1700),
    (60, 915),
    (219, 885),
    (222, 850),
    (222, 800),
    (220, 760),
    (222, 730),
    (220, 690),
    (208, 645),
    (250, 580),
]


def pattern(scoop, edge_=None):
    big = np.zeros((2600, 1408), np.uint8)
    cv2.fillPoly(big, [poly(edge_ or outer)], 255, shift=4)
    cv2.fillPoly(big, [poly(scoop)], 0, shift=4)
    return big


px = (v[:, :2] / v[:, 2:] * f + [cx, cy]).astype(np.float32)
n = normals(v, q)
isfront = np.clip((AZ + 0.012 - v[:, 2]) / 0.012 + 0.5, 0, 1)
at = lambda im: map_coordinates(im, [px[:, 1], px[:, 0]], order=1, mode='nearest').astype(float)


def signed(big):
    return (
        cv2.distanceTransform((big > 127).astype(np.uint8), cv2.DIST_L2, 5)
        - cv2.distanceTransform((big <= 127).astype(np.uint8), cv2.DIST_L2, 5)
    ).astype(np.float32)


dist = at(signed(pattern(front))) * isfront + at(signed(pattern(back, behind))) * (1 - isfront)
armpx = (0.5 - arm) * 110
dist = np.minimum(dist, armpx)
dist = np.minimum(dist, (v[:, 1] - 0.045) * 2900)
dist = np.clip(dist, -40, 40)
for _ in range(40):
    dist = M @ dist
py = px[:, 1]
middle = np.where(
    v[:, 0] > AX,
    np.interp(py, np.array([560, 640, 700, 760, 820]) / G, np.array([772, 764, 743, 729, 722]) / G),
    np.interp(py, np.array([560, 640, 700, 760, 820]) / G, np.array([236, 243, 252, 254, 254]) / G),
)
strap = 34 - np.abs(px[:, 0] - middle) - np.clip(py - 690 / G, 0, None) * 0.9
strap = np.minimum(strap, (v[:, 1] - 0.045) * 2900)
dist = np.logaddexp(dist / 5, strap / 5) * 5
for _ in range(12):
    dist = M @ dist
mask = np.clip(dist / 3 + 0.5, 0, 1)
seam = np.exp(-(((dist - 17) / 1.6) ** 2)) * (v[:, 1] < BOTTOM - 0.01)
v = v + n * (0.0017 * np.clip(dist / 5 + 0.5, 0, 1) - 0.0005 * seam)[:, None]
low = v[:, 1] > BOTTOM
keepq = ~low[q].all(1)
q = q[keepq]
v[:, 1] = np.minimum(v[:, 1], BOTTOM)
used = np.unique(q)
m_ = np.full(len(v), -1)
m_[used] = np.arange(len(used))
q, v, mask, seam, arm = m_[q], v[used], mask[used], seam[used], arm[used]
u, _, c = edges(q)
open_ = u[(c == 1)]
open_ = open_[(v[open_][:, :, 1] > BOTTOM - 0.002).all(1)]
from scipy.sparse.csgraph import connected_components

nc, lab = connected_components(coo_matrix((np.ones(len(open_)), (open_[:, 0], open_[:, 1])), (len(v), len(v))).tocsr())
addv, addq = [], []
for k in np.unique(lab[open_[:, 0]]):
    e = open_[lab[open_[:, 0]] == k]
    if len(e) < 30:
        continue
    i = len(v) + len(addv)
    addv.append(v[np.unique(e)].mean(0))
    mask, seam, arm = np.r_[mask, np.median(mask[e])], np.r_[seam, 0], np.r_[arm, 0]
    addq += [(a, b, i, i) for a, b in e]
print('bottom caps', len(addv))
v = np.concatenate([v, addv])
q = np.concatenate([q, addq])
va = np.arctan2(hv[:, 0] - AX, -(hv[:, 2] - AZ))
line = 0.062 - 0.027 * np.clip((np.abs(va) - 0.7) / 1.1, 0, 1)
hidden = ((hv[:, 1] > line - 0.005) & (sub['mask_face'] < 0.5))[hq].any(1)
neck = hv.copy()
ear = (
    (np.abs(hv[:, 0] - AX) > 0.066)
    * np.clip((-0.066 - hv[:, 1]) / 0.02, 0, 1)
    * np.clip((hv[:, 1] + 0.125) / 0.01, 0, 1)
    * (hv[:, 2] > 1.52)
)
ear = ear * np.clip((np.abs(hv[:, 0] - AX) - 0.066) / 0.01, 0, 1)
neck[:, 0] -= np.sign(hv[:, 0] - AX) * 0.009 * ear
np.savez(
    'work/body/body.npz',
    v=v.astype(np.float32),
    q=q,
    cloth=mask.astype(np.float32),
    seam=seam.astype(np.float32),
    neck=neck.astype(np.float32),
    hidden=hidden,
    arm=arm.astype(np.float32),
    uv=np.stack([np.arctan2(v[:, 0] - AX, -(v[:, 2] - AZ)) / (2 * np.pi) + 0.5, v[:, 1] / 0.47], 1).astype(np.float32),
)
print('body verts', len(v), 'nan', np.isnan(v).sum(), 'neck quads cut', hidden.sum())
