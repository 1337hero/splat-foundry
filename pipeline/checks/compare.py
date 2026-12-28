import sys, numpy as np, cv2

S = lambda x: (np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 1e-6) ** (1 / 2.4) - 0.055).clip(0, 1) * 255).astype(np.uint8)[
    ..., ::-1
]
ref = cv2.imread('refs/target.png')
r = [ref]
for n in sys.argv[2:]:
    a = np.load(f'work/hair/{n}.npy')
    r.append(cv2.resize(S(a[..., :3] + np.array([0.29, 0.28, 0.3]) * (1 - a[..., 3:])), (1408, 1408), interpolation=cv2.INTER_AREA))
cv2.imwrite(sys.argv[1], np.hstack([x[:1330, 230:1130] for x in r]))
