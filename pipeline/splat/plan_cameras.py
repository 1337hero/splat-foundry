"""Cameras around the character. Blender axes: y up, z toward the viewer of the target photo.
plan_cameras.py training <out.json>   252 views, every 14th held out of training
plan_cameras.py angles <out.json>     six hard angles for checking hair and body"""

import json, sys, numpy as np

L = np.load('work/light_scene.npz')
face = L['vertices'][L['face']].mean(0) * [1, -1, -1]
mid = face + [0, -0.055, -0.075]
eyes = face + [0, 0.02, -0.01]


def look(target, yaw, pitch, dist):
    a, b = np.radians([yaw, pitch])
    back = np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
    right = np.array([np.cos(a), 0, -np.sin(a)])
    m = np.eye(4)
    m[:3, :3] = np.stack([right, np.cross(back, right), back], 1)
    m[:3, 3] = target + back * dist
    return m.tolist()


def training(size=1000, full=168, close=84):
    rng = np.random.default_rng(1)
    low, high = np.sin(np.radians([-18, 62]))
    cams = []
    for i in range(full):
        pitch = np.degrees(np.arcsin(low + (i + 0.5) / full * (high - low)))
        cams.append(dict(c2w=look(mid, i * 137.50776 % 360, pitch, 1.6), f=size * 1.6 / 0.62, kind='full'))
    for i in range(close):
        cams.append(
            dict(
                c2w=look(eyes + rng.normal(0, 0.012, 3), rng.uniform(-75, 75), rng.uniform(-18, 38), 1.6), f=size * 1.6 / 0.27, kind='face'
            )
        )
    for i, c in enumerate(cams):
        c['holdout'] = i % 14 == 5
    return cams


def angles(size=1000):
    views = ((180, 5), (205, 42), (10, 78), (90, 12), (-90, 12), (40, 22))
    return [dict(c2w=look(mid, yaw, pitch, 1.6), f=size * 1.6) for yaw, pitch in views]


cams = dict(training=training, angles=angles)[sys.argv[1]]()
json.dump(cams, open(sys.argv[2], 'w'))
print(len(cams), 'cameras')
