"""Collect camera-space meshes, cameras and reference crops for the grey-head comparison, adding held-out splat angles."""

import sys, subprocess, numpy as np, cv2
from gnm.shape import gnm_numpy

N, S = 1408, 2816
d = np.load(sys.argv[1])
names = list(d['names'])
front = d['vertices'][names.index('b_front')]


def view(yaw):
    a = np.radians(yaw)
    back, right = np.array([np.sin(a), 0, np.cos(a)]), np.array([np.cos(a), 0, -np.sin(a)])
    return np.stack([right, np.cross(right, back), -back])


orbit = np.array([0, 0, np.exp(d['log_orbit'])])
out = {n: (d['vertices'][i], d['K'][i]) for i, n in enumerate(names)}
for yaw, cx in ((60, 0.47),):
    big = f'work/views/big{yaw}.png'
    subprocess.run(
        [
            'viewer/target/release/splat-viewer',
            'refs/reference_splat.ply',
            '--screenshot',
            big,
            '--yaw',
            str(yaw),
            '--pitch',
            '0',
            '--size',
            str(S),
        ],
        check=True,
        capture_output=True,
    )
    x0, y0 = int(cx * S) - N // 2, int(0.21 * S) - N // 2
    im = cv2.imread(big)[:, :, :3]
    crop = np.full((N, N, 3), im[0, 0])
    crop[-y0:] = im[: y0 + N, x0 : x0 + N]
    n = f'held_{yaw}'
    cv2.imwrite(f'work/grey/{n}_ref.png', crop)
    out[n] = ((front - orbit) @ (view(yaw) @ view(0).T).T + orbit, np.array([S * 7.4599 / 2.08, S / 2 - x0, S / 2 - y0]))
    rebuilt = (front - orbit) @ (view(35) @ view(0).T).T + orbit
    print('rotation check, max mm', np.abs(rebuilt - d['vertices'][names.index('c_q35')]).max() * 1000)
g = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
grp = lambda n: np.asarray(g.vertex_group_mask(n)).astype(bool)
print(sorted(g.vertex_group_names))
np.savez(
    'work/grey/scene.npz',
    names=list(out),
    vertices=np.stack([v for v, _ in out.values()]),
    K=np.stack([k for _, k in out.values()]),
    quads=np.asarray(g.quads),
    triangles=np.asarray(g.triangles),
    eyes=grp('left_eye') | grp('right_eye'),
    sockets=grp('eye_sockets'),
    upper_lip=grp('upper_lip'),
    lower_lip=grp('lower_lip'),
    skin=grp('skin'),
)
