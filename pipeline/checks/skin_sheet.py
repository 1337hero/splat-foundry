import sys, numpy as np, cv2

S = lambda x: (np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 1e-6) ** (1 / 2.4) - 0.055).clip(0, 1) * 255).astype(np.uint8)[
    ..., ::-1
]


def c(x, t):
    y = cv2.resize(x[60:690, 190:820], (800, 800), interpolation=3).copy()
    cv2.putText(y, t, (16, 38), 0, 0.95, (0, 0, 0), 6, 16)
    cv2.putText(y, t, (16, 38), 0, 0.95, (255, 255, 255), 2, 16)
    return y


r = [c(cv2.resize(cv2.imread('refs/target.png'), (1000, 1000), interpolation=3), 's11')]
for n, t in (
    ('match', 'recovered light, 3D skin'),
    ('turn', 'turned 35'),
    ('side', 'lamp moved to the other side'),
    ('orange', 'orange lamp'),
    ('turn_side', 'moved lamp, turned'),
):
    a = np.load(f'work/tex/{n}.npy')
    r.append(c(S(a[..., :3] + 0.12 * (1 - a[..., 3:])), t))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(r[:3]), np.hstack(r[3:])]))
