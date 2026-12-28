import sys, numpy as np, cv2, OpenEXR
from concurrent.futures import ThreadPoolExecutor


def convert(i):
    c = OpenEXR.File(f'work/turn/f_{i:03d}.exr').channels()
    r = c['RGBA'].pixels if 'RGBA' in c else np.stack([c[k].pixels for k in 'RGBA'], -1)
    r = r.astype(np.float32)
    x = np.clip(r[..., :3] + (1 - r[..., 3:]) * 0.29, 0, 1)
    x = np.where(x < 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)
    cv2.imwrite(f'work/turn/f_{i:03d}.png', (x[..., ::-1] * 255 + 0.5).astype(np.uint8))


list(ThreadPoolExecutor(8).map(convert, range(int(sys.argv[1]))))
