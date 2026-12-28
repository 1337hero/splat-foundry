"""Colour the body and neck so the front render matches s11. body_paint.py init | body_paint.py <render>"""

import sys, numpy as np, cv2
from scipy.ndimage import map_coordinates

L = np.load('work/light_scene.npz')
f, cx, cy = L['K']
ref = L['linear']
b = np.load('work/body/body.npz')
sub = np.load('work/tex/sub.npz')
hv = sub['skin_v']
N = 1408
rng = np.random.default_rng(3)
proj = lambda x: (x[:, :2] / x[:, 2:] * f + [cx, cy]).astype(np.float32)
low = np.clip((hv[:, 1] - 0.035) / 0.03, 0, 1) * np.clip(1 - sub['mask_face'] * 1.0, 0, 1)
low = low * low * (3 - 2 * low)
if sys.argv[1] == 'init':
    alb = np.load('work/tex/finished.npz')['skin']
    h, w = alb.shape[:2]
    print('albedo', alb.shape)
    skin = np.array([0.55, 0.34, 0.24])
    cloth = np.array([0.27, 0.28, 0.30])
    np.savez(
        'work/body/paint.npz',
        tone=np.tile(skin, (len(b['v']), 1)),
        dye=cloth * (1 - 0.3 * b['seam'][:, None]),
        neck=np.tile(skin, (len(hv), 1)),
        low=low,
        face=np.ones((len(hv), 3)),
    )
    sys.exit()
old = np.load('work/body/paint.npz')
r = np.load(sys.argv[1])
soft = cv2.GaussianBlur(ref, (0, 0), 1.0)
lum = soft @ np.array([0.2126, 0.7152, 0.0722])
rl = r[..., :3] @ np.array([0.2126, 0.7152, 0.0722])
red = soft[..., 0] / np.maximum(soft[..., 2], 1e-4)
rr = r[..., 0] / np.maximum(r[..., 2], 1e-4)
yy = np.arange(N)[:, None] * np.ones(N)
strand = cv2.morphologyEx(
    cv2.GaussianBlur(ref @ np.array([0.2126, 0.7152, 0.0722]), (0, 0), 0.8).astype(np.float32), cv2.MORPH_BLACKHAT, np.ones((21, 21))
)
disc = lambda k_: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_, k_))
hairish = (cv2.dilate(((lum < 0.1) | (rl < 0.07)).astype(np.uint8), disc(35)) > 0) | (
    cv2.dilate((strand > 0.07).astype(np.uint8), disc(9)) > 0
)
ok = (yy > 815) & ~hairish & (r[..., 3] > 0.99)
flesh, fabric = ok & (red > 1.45) & (rr > 1.35), ok & (red < 1.15) & (rr < 1.25)
flesh, fabric = (cv2.erode(m_.astype(np.uint8), disc(7)) > 0 for m_ in (flesh, fabric))
print('usable px', flesh.sum(), fabric.sum())


def field(m, s):
    q = np.log(np.maximum(soft, 1e-4) / np.maximum(cv2.GaussianBlur(r[..., :3], (0, 0), 1.0), 1e-4))
    q = np.clip(q, -1.4, 1.4)
    g_ = q.mean(2, keepdims=True)
    mid_ = np.median((q - g_)[m], 0)
    q = g_ + mid_ + np.clip(q - g_ - mid_, -0.1, 0.1)
    w = m.astype(np.float32)
    med = np.median(q[m], 0)
    num, den = np.zeros_like(q), np.zeros_like(w)
    for sig, wt in ((s, 1.0), (60, 1e-3), (200, 1e-6)):
        num += wt * cv2.GaussianBlur((q * w[..., None]).astype(np.float32), (0, 0), sig)
        den += wt * cv2.GaussianBlur(w, (0, 0), sig)
    print('error before', np.abs(np.exp(q[m]) - 1).mean().round(3), 'median ratio', np.exp(med).round(3))
    return np.exp((num + 1e-9 * med) / (den + 1e-9)[..., None]).astype(np.float32)


A, C = field(flesh, 14), field(fabric, 25)
pb, ps = proj(b['v']), proj(hv)
get = lambda im, p: np.stack([map_coordinates(im[..., i], [p[:, 1], p[:, 0]], order=1, mode='nearest') for i in range(3)], 1)
hat = lambda im: cv2.morphologyEx(cv2.GaussianBlur(im.astype(np.float32), (0, 0), 0.8), cv2.MORPH_BLACKHAT, np.ones((21, 21)))
dim = lambda im: cv2.GaussianBlur(im.astype(np.float32), (0, 0), 1.5) < 0.8 * cv2.GaussianBlur(im.astype(np.float32), (0, 0), 14)
near = cv2.dilate(((lum < 0.1) | (rl < 0.1)).astype(np.uint8), disc(13)) > 0
cheek = (
    (yy < 850) & ~near & (r[..., 3] > 0.99) & (red > 1.3) & (rr > 1.3) & (cv2.dilate((dim(lum) | dim(rl)).astype(np.uint8), disc(9)) == 0)
)
lips = np.zeros((N, N), np.uint8)
cv2.fillPoly(lips, [np.array([(590, 640), (830, 640), (830, 740), (590, 740)])], 1)
cheek &= lips == 0
print('forehead covered', cheek[230:380, 560:720].mean().round(2))
E = field(cheek, 12)
tint = E / E.mean(2, keepdims=True)
E = np.clip(tint, 0.8, 1.25) * np.clip(E.mean(2, keepdims=True), 0.93, 1.07)
fz = np.clip((cv2.GaussianBlur(cheek.astype(np.float32), (0, 0), 22) - 0.1) / 0.35, 0, 1)
E = 1 + (E - 1) * fz[..., None]
facing = np.clip((np.median(hv[:, 2]) - hv[:, 2]) / 0.02, 0, 1)[:, None]
calm = lambda f_: f_ * np.clip(f_.mean(1, keepdims=True), 0.9, 1.1) / f_.mean(1, keepdims=True)
mid_tone = np.median(old['tone'][b['cloth'] < 0.1] * get(A, pb)[b['cloth'] < 0.1], 0)
even = lambda v_: v_.mean(1, keepdims=True) * (v_ / v_.mean(1, keepdims=True)) ** 0.85 * (mid_tone / mid_tone.mean()) ** 0.15
level = lambda v_: even(v_) * (np.clip((v_ / mid_tone).mean(1), 0.82, 1.25) / (v_ / mid_tone).mean(1))[:, None]
np.savez(
    'work/body/paint.npz',
    tone=level(old['tone'] * get(A, pb)),
    dye=np.clip(old['dye'] * get(C, pb), 0.01, 0.85),
    neck=level(old['neck'] * get(A, ps)),
    low=low,
    face=calm(np.clip(old['face'] * (1 + (get(E, ps) - 1) * facing), 0.7, 1.4)),
)
