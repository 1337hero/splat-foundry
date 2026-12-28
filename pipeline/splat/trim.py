"""Cut the trained splat clean at the bottom of the bust and drop oversized splats that hang below it. trim.py <in.ply> <out.ply>"""

import sys, numpy as np

SCALE, HEIGHT, BUST_BOTTOM = 3.35, 0.52, -0.335
raw = open(sys.argv[1], 'rb').read()
end = raw.index(b'end_header\n') + 11
header = raw[:end].decode()
names = [line.split()[-1] for line in header.splitlines() if line.startswith('property')]
count = int(header.split('element vertex ')[1].split()[0])
splats = np.frombuffer(raw[end:], '<f4').reshape(count, len(names))
column = lambda *keys: splats[:, [names.index(k) for k in keys]]

L = np.load('work/light_scene.npz')
face_y = -L['vertices'][L['face']].mean(0)[1]
floor = (BUST_BOTTOM - face_y) * SCALE + HEIGHT
size = np.exp(column('scale_0', 'scale_1', 'scale_2'))
quat = column('rot_0', 'rot_1', 'rot_2', 'rot_3')
w, x, y, z = (quat / np.linalg.norm(quat, axis=1, keepdims=True)).T
vertical = np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1)
reach = np.linalg.norm(vertical * size, axis=1)
height = column('y')[:, 0]
keep = (height > floor - 0.012) & (height - 2 * reach > floor - 0.035)
header = header.replace(f'element vertex {count}', f'element vertex {keep.sum()}')
open(sys.argv[2], 'wb').write(header.encode() + splats[keep].tobytes())
print('splats kept', keep.sum(), 'dropped', (~keep).sum())
