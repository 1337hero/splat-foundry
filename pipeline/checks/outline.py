import sys, numpy as np, cv2

ref = cv2.imread('refs/target.png')
bg = np.median(ref[40:300, 40:250].reshape(-1, 3), 0)
d1 = np.abs(ref.astype(float) - bg).max(2) > 45
lum = cv2.imread('refs/target.png', 0).astype(np.float32) / 255
det = lambda g: np.std((cv2.GaussianBlur(g, (0, 0), 1) - cv2.GaussianBlur(g, (0, 0), 6))[M])
M = np.zeros((1408, 1408), bool)
M[100:380, 470:700] = True
M[480:1050, 380:530] = True
print('photo lock contrast %.4f' % det(lum))
for n in sys.argv[1:]:
    a = np.load(f'work/hair/{n}.npy')
    m = a[..., 3] > 0.5
    e = []
    for y in range(60, 880):
        x1, x2 = np.flatnonzero(d1[y]), np.flatnonzero(m[y])
        e += [x2[0] - x1[0], x1[-1] - x2[-1]]
    e = np.abs(e)
    g = (
        np.where(a[..., :3] <= 0.0031308, a[..., :3] * 12.92, 1.055 * np.maximum(a[..., :3], 1e-6) ** (1 / 2.4) - 0.055).clip(0, 1)
        @ np.array([0.2126, 0.7152, 0.0722])
    ).astype(np.float32)
    print(
        n, 'outline median %.1f mean %.1f p90 %.1f px of 1408 | lock contrast %.4f' % (np.median(e), e.mean(), np.percentile(e, 90), det(g))
    )
