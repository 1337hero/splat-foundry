"""Cut the base hair into layers and add the locks traced from s11. strands_base.npz -> strands.npz"""

import json, numpy as np, cv2
from scipy.ndimage import gaussian_filter1d, distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree
from hair_common import N, PTS, above, cx, cy, f, front_face, hn, hv, lum, proj, rng, srgb

cfg = json.load(open('configs/hair_layers.json'))
B0 = np.load('work/hair/strands_base.npz')
P, kind, shade = B0['p'].astype(np.float64), B0['kind'], B0['shade']
t = np.linspace(0, 1, PTS)


def resample(s, n=PTS):
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]
    q = np.linspace(0, l[-1], n)
    return np.stack([np.interp(q, l, s[:, i]) for i in range(s.shape[1])], 1)


groom = np.load('work/hair/groom.npz')
S, sh, fronts = groom['p'].astype(np.float64), groom['shade'], groom['ahead']
pick = rng.random(len(S)) < np.where(fronts, cfg['keep'], 1.0)
S, sh, fronts = S[pick], sh[pick], fronts[pick]

black = cv2.morphologyEx(cv2.GaussianBlur(lum, (0, 0), 0.7), cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
soft = cv2.GaussianBlur(lum, (0, 0), 0.7)
red = (srgb[..., 0] - srgb[..., 2]) / (srgb.max(2) + 0.02)
bg = np.median(srgb[40:300, 40:250].reshape(-1, 3), 0)
view = lambda p: (np.array(p) * 2700 / 2576 + [230, 0]).round().astype(np.int32)
features = np.zeros((N, N), np.uint8)
cv2.fillPoly(features, [view([(304, 372), (420, 392), (500, 388), (640, 362), (652, 470), (560, 715), (370, 715), (292, 470)])], 1)
features = features > 0
warm = cv2.GaussianBlur(srgb[..., 0] - srgb[..., 2], (0, 0), 0.7)
window = np.zeros((N, N), bool)
window[215:470, 500:780] = True
peek = window & (warm > 0.12) & (soft > 0.17)
core = (soft < 0.33) & ~features & ~peek
core[1300:] = False
n_, lab_, st_, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
core = lab_ == st_[1:, 4].argmax() + 1
near_hair = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
around = cv2.GaussianBlur(srgb, (0, 0), 9)
air = np.abs(cv2.medianBlur((srgb * 255).astype(np.uint8), 21) / 255.0 - bg).max(2) < 0.09
air[880:] = False
flesh = cv2.medianBlur((np.clip(red, 0, 1) * 255).astype(np.uint8), 21) > 45
thin = (black > np.where(air, 0.032, 0.05)) & (near_hair < 75) & (air | flesh) & ~features & (soft < 0.5) & ~peek
strict = core | thin
n_, lab_, st_, _ = cv2.connectedComponentsWithStats(strict.astype(np.uint8))
big = st_[:, 4] > 70
big[0] = False
strict = big[lab_]
bq = proj(P[kind == 0].reshape(-1, 3))
bz = P[kind == 0].reshape(-1, 3)[:, 2]
ok_ = ((bq >= 0) & (bq < N)).all(1)
bq, bz = (bq[ok_] / 16).astype(int), bz[ok_]
order = np.lexsort((bz, bq[:, 1] * 88 + bq[:, 0]))
key = (bq[:, 1] * 88 + bq[:, 0])[order]
first_, cnt_ = np.unique(key, return_index=True, return_counts=True)[1:]
surf = np.full(88 * 88, np.nan)
sel_ = cnt_ > 25
surf[key[first_[sel_]]] = bz[order][(first_ + cnt_ * 0.06).astype(int)[sel_]]
surf = surf.reshape(88, 88)
hole = np.isnan(surf)
surf = surf[tuple(distance_transform_edt(hole, return_distances=False, return_indices=True))]
surf = cv2.medianBlur(surf.astype(np.float32), 5)
surf = cv2.resize(cv2.GaussianBlur(surf, (0, 0), 1.6), (N, N), interpolation=cv2.INTER_CUBIC)
bodyv = np.load('work/body/body.npz')['v'].astype(float)
bp_ = proj(bodyv)
ok_ = ((bp_ >= 0) & (bp_ < N)).all(1)
cell_ = (bp_[ok_] / 8).astype(int)
front_ = np.full((N // 8, N // 8), 9.0)
np.minimum.at(front_, (cell_[:, 1], cell_[:, 0]), bodyv[ok_, 2])
front_ = cv2.resize(front_.astype(np.float32), (N, N))
need = np.where(front_ < 3, np.clip(surf + 0.012 - front_, 0, 0.05), 0) * (cv2.dilate(strict.astype(np.uint8), np.ones((9, 9))) > 0)
print('hair moved clear of body mm', (need.max() * 1000).round(1))
need = cv2.GaussianBlur(cv2.dilate(need.astype(np.float32), np.ones((31, 31))), (0, 0), 20)
surf = surf - need
inner = cv2.distanceTransform(strict.astype(np.uint8), cv2.DIST_L2, 5)
fd = cv2.GaussianBlur(lum, (0, 0), 0.8)
gx, gy = cv2.Sobel(fd, cv2.CV_32F, 1, 0), cv2.Sobel(fd, cv2.CV_32F, 0, 1)
J2 = [cv2.GaussianBlur(x, (0, 0), 1.7) for x in (gx * gx, gy * gy, gx * gy)]
th = 0.5 * np.arctan2(2 * J2[2], J2[0] - J2[1]) + np.pi / 2
c2, s2 = np.cos(2 * th), np.sin(2 * th)
look = lambda im, q: map_coordinates(im, [q[:, 1], q[:, 0]], order=1, mode='nearest')


def walk(p, d, steps):
    path = [p.copy()]
    alive = np.ones(len(p), bool)
    n = np.zeros(len(p), int)
    miss = np.zeros(len(p))
    for _ in range(steps):
        a = 0.5 * np.arctan2(look(s2, p), look(c2, p))
        u = np.stack([np.cos(a), np.sin(a)], 1)
        u *= np.sign((u * d).sum(1) + 1e-9)[:, None]
        w = 0.35 * np.clip((u * d).sum(1), 0, 1)[:, None]
        e = d * (1 - w) + u * w
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        y = p + e * 2
        miss = np.where(look(strict.astype(np.float32), y) < 0.4, miss + 1, 0)
        alive &= (miss < 3) & (y > 2).all(1) & (y < N - 3).all(1)
        p = np.where(alive[:, None], y, p)
        d = np.where(alive[:, None], e, d)
        n += alive
        path.append(p.copy())
        if not alive.any():
            break
    return np.stack(path, 1), n


def seeds(where, count):
    yy, xx = np.nonzero(where)
    k = rng.integers(len(yy), size=count)
    return np.stack([xx[k], yy[k]], 1).astype(float) + rng.random((count, 2))


seed = np.concatenate([seeds(strict, cfg['locks']), seeds(strict & (inner < 7), cfg['wisps'])])
a = 0.5 * np.arctan2(look(s2, seed), look(c2, seed))
d0 = np.stack([np.cos(a), np.sin(a)], 1)
d0 *= np.sign(d0[:, 1] + 0.15 * np.sign(seed[:, 0] - 765) * d0[:, 0] + 1e-9)[:, None]
dn, ln = walk(seed, d0, 190)
up, lu = walk(seed, -d0, 90)
new, news = [], []
rel = np.log(np.clip(fd, 0.02, 1) / np.clip(cv2.GaussianBlur(lum, (0, 0), 16), 0.02, 1))
for i in np.flatnonzero(ln + lu > 40):
    q = np.concatenate([up[i, lu[i] : 0 : -1], dn[i, : ln[i] + 1]])
    q = resample(q)
    q = gaussian_filter1d(q, 1.3, axis=0, mode='nearest')
    wide = np.clip(gaussian_filter1d(look(inner, q), 3), 0.5, rng.uniform(0.6, 2.2))
    count = int(rng.integers(3, 7) * (1 + wide.mean() * 0.7))
    tan = np.gradient(q, axis=0)
    ang = np.unwrap(np.arctan2(tan[:, 1], tan[:, 0]))
    if np.ptp(ang) > 2.1 or (q[-1, 1] - q[0, 1] < 0.62 * np.linalg.norm(np.diff(q, axis=0), axis=1).sum() and q[:, 1].mean() > 330):
        continue
    wide = np.minimum(wide, np.r_[wide[:20], np.minimum.accumulate(wide[20:])])
    nor = np.stack([-tan[:, 1], tan[:, 0]], 1) / (np.linalg.norm(tan, axis=1, keepdims=True) + 1e-6)
    z0 = look(surf, q)
    fit = np.polyfit(t, z0, 2)
    z0 = np.polyval(fit, t)
    if (
        np.abs(np.diff(z0 + look(need, q))).sum() > (0.09 if q[:, 1].mean() < 600 else 0.045)
        or (q[-1, 1] > 700 and z0[-1] + look(need, q[-1:])[0] > front_face + 0.115)
        or np.abs(look(surf, q) - z0).max() > 0.03
    ):
        continue
    emerge = 0.007 * np.clip(1 - t / 0.25, 0, 1) ** 1.5 * (look(inner, q)[0] > 4)
    seen = look(rel, q)[4:36].mean()
    tone = np.clip(seen * 1.9 + rng.normal(0, 0.1), -0.6, 0.6)
    proud = np.clip(0.003 + 0.034 * seen + rng.normal(0, 0.0014), -0.009, 0.012)
    fine = look(near_hair, q)[10:].mean() > 1.5
    count = int(rng.integers(1, 4)) if fine else count
    for _ in range(count):
        off = rng.normal(0, 0.5)
        body = (
            off * wide * (1 - 0.93 * np.clip((t - 0.5) / 0.5, 0, 1) ** 1.4)
            + gaussian_filter1d(rng.normal(size=PTS), 5) * (1.8 * t + 2.5 * t**3)
            + rng.normal(0, 2.2) * t**1.5
        )
        r = q + nor * body[:, None]
        z_ = z0 - proud + emerge + rng.normal(0, 0.0012)
        w = np.concatenate([(r - [cx, cy]) / f * z_[:, None], z_[:, None]], 1)
        new.append(resample(w[: max(14, int(PTS * (1 - 0.5 * rng.beta(1, 2))))]))
        news.append(tone + rng.normal(0, 0.24))
new = np.stack(new)
news = np.array(news)
for _ in range(3):
    q = proj(S.reshape(-1, 3))
    inside_ = ((q > 0) & (q < N - 1)).all(1)
    z_ = S.reshape(-1, 3)[:, 2]
    cover = look(surf, q) + np.repeat(rng.uniform(0.002, 0.012, len(S)), PTS)
    lag = np.where(inside_ & (z_ < np.median(hv[:, 2]) + 0.02), np.clip(cover - z_, 0, 0.06), 0).reshape(S.shape[:2])
    lag = gaussian_filter1d(lag, 2, axis=1, mode='nearest') * np.minimum(1, t * 7)[None]
    S = S * (1 + lag / S[..., 2])[..., None]
    h, i = above(S.reshape(-1, 3))
    S = (S.reshape(-1, 3) + hn[i] * np.where((h < 0.0008) & (h > -0.03), 0.0008 - h, 0)[:, None]).reshape(S.shape)
void = cv2.distanceTransform((~strict).astype(np.uint8), cv2.DIST_L2, 5)
q = np.clip(proj(new.reshape(-1, 3)).astype(int), 0, N - 1)
spill = (void[q[:, 1], q[:, 0]] > np.where(window[q[:, 1], q[:, 0]], 0.9, 1.6)).reshape(new.shape[:2])
spill &= np.roll(spill, -1, 1)
spill[:, -1] = False
first = np.where(spill.any(1), spill.argmax(1), PTS)
fine_ok = first > 10
print('spilling locks trimmed', (first < PTS).sum())
for i in np.flatnonzero(fine_ok & (first < PTS)):
    new[i] = resample(new[i, : first[i]])
new, news = new[fine_ok], news[fine_ok]
k = rng.choice(len(new), cfg['cross'])
fly = new[k].copy()
lean = rng.normal(0, 0.1, len(k))
arm = fly - fly[:, :1]
bend = lean[:, None] * (0.4 + 0.6 * t[None])
fly[..., 0] = fly[:, :1, 0] + arm[..., 0] * np.cos(bend) - arm[..., 1] * np.sin(bend)
fly[..., 1] = fly[:, :1, 1] + arm[..., 0] * np.sin(bend) + arm[..., 1] * np.cos(bend)
wob = gaussian_filter1d(rng.normal(size=fly.shape), 6, axis=1, mode='nearest')
fly += wob * (0.004 * t)[None, :, None]
fly *= (1 - rng.uniform(0.0008, 0.003, len(k)) / fly[:, 20, 2])[:, None, None]
q = proj(fly.reshape(-1, 3))
iq = np.clip(q.astype(int), 0, N - 1)
lost = (void[iq[:, 1], iq[:, 0]] > np.where(air[iq[:, 1], iq[:, 0]] | (iq[:, 1] > 860), 14, 1.0)).reshape(fly.shape[:2])
cut_ = np.where(lost.any(1), lost.argmax(1), PTS)
good = cut_ > 14
fly = np.stack([resample(x[:c_]) for x, c_ in zip(fly[good], cut_[good])])
fly_tone = np.clip(news[k[good]] + rng.normal(0.05, 0.2, good.sum()), -0.6, 0.6)
print('crossing strands', len(fly))
edge = np.flatnonzero(
    (lambda e: (inner[e[:, 1], e[:, 0]] < 5) & strict[e[:, 1], e[:, 0]] & (e[:, 1] > 380))(np.clip(proj(new[:, 24]).astype(int), 0, N - 1))
)
k = rng.choice(edge, cfg['fray'])
fr = new[k].copy()
stray_ = gaussian_filter1d(rng.normal(size=fr.shape), 9, axis=1, mode='nearest')
stray_ /= stray_.std()
lead = np.sign(rng.normal(size=cfg['fray'])) * rng.uniform(0.001, 0.009, cfg['fray'])
u_ = np.clip((t - 0.35) / 0.65, 0, 1)
fr += stray_ * (0.0022 * u_)[None, :, None]
fr[..., 0] += lead[:, None] * u_[None] ** 1.8
new = np.concatenate([new, fr, fly])
news = np.r_[news, news[k], fly_tone]
h, i = above(new.reshape(-1, 3))
new = (new.reshape(-1, 3) + hn[i] * np.where((h < 0.001) & (h > -0.03), 0.001 - h, 0)[:, None]).reshape(new.shape)

frontv = hv[hv[:, 2] < np.median(hv[:, 2]) + 0.03]
coarse = np.stack(np.meshgrid(np.arange(0, N, 8), np.arange(0, N, 8)), -1).reshape(-1, 2).astype(float)
_, j = cKDTree(proj(frontv)).query(coarse, k=4)
headz_ = cv2.resize(frontv[j, 2].min(1).reshape(N // 8, N // 8).astype(np.float32), (N, N))
gapy = cv2.distanceTransform((~(strict | (soft < 0.36) & ~features & ~peek)).astype(np.uint8), cv2.DIST_L2, 5)
q = proj(S.reshape(-1, 3))
iq = np.clip(q.astype(int), 0, N - 1)
ok = ((q >= 0) & (q < N)).all(1)
fz = S.reshape(-1, 3)[:, 2] < headz_[iq[:, 1], iq[:, 0]] + 0.02
clean = air
hit = (
    ok
    & (gapy[iq[:, 1], iq[:, 0]] > np.where(window[iq[:, 1], iq[:, 0]], 0.9, 1.2))
    & (
        fz
        | window[iq[:, 1], iq[:, 0]] & np.repeat(fronts, PTS)
        | (gapy[iq[:, 1], iq[:, 0]] > 7) & (iq[:, 1] > 860) & (iq[:, 1] < 1090) & (iq[:, 0] < 480)
        | clean[iq[:, 1], iq[:, 0]]
        | (np.repeat(fronts, PTS) & (gapy[iq[:, 1], iq[:, 0]] > 3))
    )
).reshape(S.shape[:2])
hit &= np.roll(hit, -1, 1) | (np.arange(PTS) == PTS - 1)
hit[rng.random(len(S)) < 0.01] = False
first = np.where(hit.any(1), hit.argmax(1), PTS)
live = first > 7
for i in np.flatnonzero(live & (first < PTS)):
    S[i] = resample(S[i, : max(4, first[i] - rng.integers(0, 3))])
S *= np.where(fronts, 1 + 0.003 / S[:, 20, 2], 1)[:, None, None]
h, i = above(S.reshape(-1, 3))
S = (S.reshape(-1, 3) + hn[i] * np.where((h < 0.0006) & (h > -0.03), 0.0006 - h, 0)[:, None]).reshape(S.shape)
face_pts = hv[hv[:, 2] < np.median(hv[:, 2])]
face_tree = cKDTree(proj(face_pts))
T = lambda pts: np.array(pts, float) / 5 + [470, 280]
C = lambda pts: np.array(pts, float) / 1.6 + [300, 250]
drawn = [
    (T([(520, -60), (400, 180), (350, 330), (322, 480), (308, 600), (290, 720), (255, 860), (238, 950)]), 2.6, 70),
    (T([(740, -80), (540, 230), (450, 400), (370, 540), (320, 660), (270, 800), (243, 910)]), 2.8, 90),
    (T([(860, -80), (650, 260), (560, 380), (460, 500), (390, 600), (330, 710)]), 2.4, 60),
    (T([(1330, -330), (1130, -130), (980, 20), (740, 260), (620, 370), (520, 480), (425, 590)]), 1.8, 40),
    (T([(1480, -400), (1230, -150), (1010, 80), (850, 215), (700, 310), (590, 350)]), 0.7, 5),
    (T([(1500, -390), (1240, -110), (1020, 105), (850, 250), (720, 390), (560, 460)]), 0.8, 5),
    (T([(1420, -370), (1200, -100), (1000, 145), (840, 300), (640, 460), (480, 590)]), 0.8, 6),
    (C([(262, 60), (300, 180), (335, 300), (362, 420), (373, 500), (360, 570), (322, 628)]), 7.0, 260),
    (C([(225, 80), (270, 230), (312, 380), (342, 480), (347, 560), (322, 612), (296, 630)]), 5.0, 150),
    (C([(270, 150), (318, 300), (352, 430), (368, 520), (358, 590)]), 2.5, 50),
]
hand, hand_tone = [], []
for pts, wide_, count in drawn:
    q = gaussian_filter1d(resample(pts), 2.5, axis=0, mode='nearest')
    tan = np.gradient(q, axis=0)
    nor = np.stack([-tan[:, 1], tan[:, 0]], 1) / np.linalg.norm(tan, axis=1, keepdims=True)
    _, j = face_tree.query(q, k=6)
    under = gaussian_filter1d(face_pts[j, 2].min(1), 3)
    start = np.minimum(look(surf, q), under) - 0.002
    blend = np.clip(t / 0.45, 0, 1)
    z0 = -0.003 * (wide_ > 2.45) * (pts[0][1] > 280) + gaussian_filter1d(start * (1 - blend) + (under - 0.0035) * blend, 3, mode='nearest')
    for _ in range(count):
        off = rng.normal(0, 0.55)
        body = off * wide_ * (1 - 0.9 * np.clip((t - 0.35) / 0.65, 0, 1) ** 1.2) + gaussian_filter1d(rng.normal(size=PTS), 7) * 1.3 * t
        p = q + nor * body[:, None]
        z_ = z0 - 0.0012 * np.abs(rng.normal())
        w = np.concatenate([(p - [cx, cy]) / f * z_[:, None], z_[:, None]], 1)
        hand.append(resample(w[: max(20, int(PTS * (1 - 0.22 * rng.beta(1, 2.5))))]))
        hand_tone.append(rng.normal(-0.1, 0.22))
new = np.concatenate([new, np.stack(hand)])
news = np.r_[news, hand_tone]
rest = kind > 0
print('base', live.sum(), 'dropped', (~live).sum(), 'photo locks', (ln + lu > 22).sum(), 'strands', len(new))
BD = np.load('work/body/body.npz')
bv_, bq_ = BD['v'].astype(float), BD['q']
use = np.unique(bq_)
fn_ = np.cross(bv_[bq_[:, 2]] - bv_[bq_[:, 0]], bv_[bq_[:, 3]] - bv_[bq_[:, 1]])
bn_ = np.zeros_like(bv_)
[np.add.at(bn_, bq_[:, c_], fn_) for c_ in range(4)]
bv_, bn_ = bv_[use], bn_[use]
bn_ /= np.linalg.norm(bn_, axis=1, keepdims=True) + 1e-12
bn_ *= np.sign(np.median((bn_ * (bv_ - [0.008, 0.25, 1.612]))[:, [0, 2]].sum(1)))
bt_ = cKDTree(bv_)


def drape(H, low_, high_):
    gap = rng.uniform(low_, high_, len(H))
    far_ = np.repeat(gap + rng.uniform(0.004, 0.014, len(H)), PTS)
    for _ in range(6):
        q = H.reshape(-1, 3)
        w_ = np.clip((q[:, 1] - 0.045) / 0.07, 0, 1)
        near_ = w_ > 0
        _, j_ = bt_.query(q[near_], k=6, workers=-1)
        m_ = bn_[j_].mean(1)
        m_ /= np.linalg.norm(m_, axis=1, keepdims=True) + 1e-9
        h_ = ((q[near_] - bv_[j_].mean(1)) * m_).sum(1)
        pull_ = np.zeros((len(q), 3))
        pull_[near_] = -m_ * (np.clip(h_ - far_[near_], 0, 0.05) * w_[near_] * 0.5)[:, None]
        H = H + gaussian_filter1d(pull_.reshape(H.shape), 3, axis=1, mode='nearest')
    for _ in range(3):
        q = H.reshape(-1, 3)
        near_ = q[:, 1] > 0.02
        g_, j_ = bt_.query(q[near_], workers=-1)
        h_ = ((q[near_] - bv_[j_]) * bn_[j_]).sum(1)
        lift = np.zeros((len(q), 3))
        want = np.repeat(gap, PTS)[near_]
        lift[near_] = bn_[j_] * np.clip(want - h_, 0, 0.09)[:, None] * (h_ < want)[:, None]
        lift = gaussian_filter1d(lift.reshape(H.shape), 1.2, axis=1, mode='nearest')
        H = H + lift
    return H


tied = new[:, 0, 1] < 0.10
print('loose pieces dropped', (~tied).sum())
new, news = new[tied], np.asarray(news)[tied]
S, new = drape(S, 0.001, 0.006), drape(new, 0.003, 0.009)
A = np.concatenate([S[live], new, P[rest]])
print('nan', np.isnan(A).sum())
np.savez(
    'work/hair/strands.npz',
    p=A.astype(np.float32),
    kind=np.r_[np.zeros(live.sum() + len(new)), kind[rest]].astype(int),
    shade=np.r_[sh[live], news, shade[rest]].astype(np.float32),
)
cv2.imwrite('work/hair/lockmask.png', strict.astype(np.uint8)[:1330, 230:1130] * 255)
