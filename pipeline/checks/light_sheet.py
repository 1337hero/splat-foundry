import json, numpy as np, cv2

d = np.load('work/light_scene.npz')
ref = d['linear']
a = np.load('work/skin/full.npy')
rig = json.load(open('work/rig.json'))
print(rig)
mask = cv2.resize(np.load('work/skin_mask.npy').astype(np.uint8), (1408, 1408), interpolation=cv2.INTER_NEAREST).astype(bool)
mask[820:] = False
m = a[..., :3] * rig['tint']
m = m * np.median(ref[mask] / m[mask])
bg = np.median(ref[40:300, 40:250].reshape(-1, 3), 0)
al = a[..., 3:]
m = a[..., :3] * 0 + m + bg * (1 - al)
srgb = lambda x: (np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 1e-6) ** (1 / 2.4) - 0.055).clip(0, 1) * 255).astype(np.uint8)[
    ..., ::-1
]
grey = lambda x: srgb(np.repeat((x @ [0.2126, 0.7152, 0.0722])[..., None], 3, 2) * 1.15)
big = lambda x: cv2.resize(x[0:1000, 210:1210], (900, 900), interpolation=cv2.INTER_AREA)
face = lambda x: cv2.resize(x[230:880, 395:1045], (900, 900), interpolation=cv2.INTER_CUBIC)
sheet = np.vstack([np.hstack([big(srgb(ref)), big(srgb(m))]), np.hstack([face(grey(ref)), face(grey(m))])]).copy()
for t, x, y in (
    ('s11', 20, 45),
    ('plain skin, recovered light, stand-in hair', 920, 45),
    ('s11, shading only', 20, 945),
    ('recovered light, shading only', 920, 945),
):
    cv2.putText(sheet, t, (x, y), 0, 1.0, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(sheet, t, (x, y), 0, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
cv2.imwrite('work/checks/light.png', sheet)
