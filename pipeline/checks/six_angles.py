"""Tile the six hard-angle renders into one picture. six_angles.py <folder> <out.png>"""

import sys, cv2, numpy as np, OpenEXR


def load(i):
    a = OpenEXR.File(f'{sys.argv[1]}/v_{i:03d}.exr').channels()['RGBA'].pixels.astype(np.float32)
    c = a[..., :3] + (1 - a[..., 3:]) * 0.32
    c = np.where(c < 0.0031308, c * 12.92, 1.055 * np.maximum(c, 1e-6) ** (1 / 2.4) - 0.055)
    return (c.clip(0, 1) * 255).astype(np.uint8)[..., ::-1]


tiles = [load(i) for i in range(6)]
cv2.imwrite(sys.argv[2], np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))
