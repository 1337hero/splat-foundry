"""Fine skin detail (pores, freckles) from s11, extended over hidden skin. -> work/body/skin_detail.npy"""

import numpy as np, cv2

L = np.load('work/light_scene.npz')
ref = L['linear'].astype(np.float32)
N = 1408
W = np.array([0.2126, 0.7152, 0.0722], np.float32)
lum = cv2.GaussianBlur(ref, (0, 0), 1.0) @ W
red = cv2.GaussianBlur(ref, (0, 0), 1.5)
red = red[..., 0] / np.maximum(red[..., 2], 1e-4)
strand = cv2.morphologyEx(cv2.GaussianBlur(ref @ W, (0, 0), 0.8), cv2.MORPH_BLACKHAT, np.ones((21, 21)))
disc = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
ok = (red > 1.45) & (lum > 0.15) & (np.arange(N)[:, None] > 830)
ok &= ~(cv2.dilate((strand > 0.05).astype(np.uint8), disc(7)) > 0)
ok = cv2.erode(ok.astype(np.uint8), disc(15)).astype(np.float32)
low = cv2.GaussianBlur(ref * ok[..., None], (0, 0), 9) / np.maximum(cv2.GaussianBlur(ok, (0, 0), 9), 1e-3)[..., None]
D = np.where(ok[..., None] > 0, np.clip(ref / np.maximum(low, 1e-3), 0.75, 1.25), 1)
best = max(((ok[y : y + 150, x : x + 200].mean(), y, x) for y in range(1000, 1250, 10) for x in range(500, 900, 10)))
print('source patch', best)
_, y, x = best
t = D[y : y + 150, x : x + 200]
t = np.concatenate([t, t[::-1]])
t = np.concatenate([t, t[:, ::-1]], 1)
tile = np.tile(t, (6, 5, 1))[:N, :N]
m = cv2.GaussianBlur(ok, (0, 0), 5)[..., None]
np.save('work/body/skin_detail.npy', (D * m + tile * (1 - m)).astype(np.float32))
print('detail std', D[ok > 0].std().round(4))
