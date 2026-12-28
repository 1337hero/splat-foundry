"""region_scores.py <name>... : colour error (dE76, blurred 2 px) against s11 for each region"""

import sys, numpy as np, cv2

ref = np.load('work/light_scene.npz')['linear'].astype(np.float32)
srgb = lambda x: np.where(x < 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055).clip(0, 1).astype(np.float32)
lab = lambda x: cv2.cvtColor(srgb(cv2.GaussianBlur(x, (0, 0), 2)), cv2.COLOR_RGB2LAB)
R = lab(ref)
boxes = dict(
    forehead=(230, 385, 590, 860),
    eyes=(425, 510, 500, 1010),
    nose=(480, 640, 670, 840),
    cheek_L=(540, 680, 480, 640),
    cheek_R=(540, 680, 860, 1000),
    lips=(680, 765, 640, 880),
    chin=(780, 850, 660, 860),
    neck=(890, 1040, 620, 880),
    chest=(1140, 1300, 600, 880),
    hair_top=(60, 200, 480, 1000),
    hair_low=(950, 1150, 170, 450),
)
for n in sys.argv[1:]:
    r = np.load(f'work/hair/{n}.npy')[..., :3].astype(np.float32)
    d = np.linalg.norm(lab(r) - R, axis=2)
    print(n, ' '.join(f'{k} {np.median(d[a:b, c:e]):.1f}' for k, (a, b, c, e) in boxes.items()))
