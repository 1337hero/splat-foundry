"""Adds the upper-lid crease and writes base mesh parts with UVs for the textured render. -> work/tex/base.npz"""

import numpy as np
from gnm.shape import gnm_numpy

g = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
grp = lambda n: np.asarray(g.vertex_group_mask(n)).astype(bool)
d = np.load('work/light_scene.npz')
v = np.load('work/vertices_detail.npy').copy()
n = np.load('work/detail.npz')['normal']
Q, U, tile = np.asarray(g.quads), np.asarray(g.quad_uvs_udim), np.asarray(g.quad_udim_tiles)
sk = np.unique(Q[tile == 1001])
in_skin = np.zeros(len(v), bool)
in_skin[sk] = True
for side in ('left_eye', 'right_eye'):
    ball = v[grp(side)]
    c = ball.mean(0)
    lid = in_skin & (np.linalg.norm(v - c, axis=1) < 0.028) & ~grp('eye_sockets')
    rim = in_skin & grp('eye_sockets') & (np.linalg.norm(v - c, axis=1) < 0.02)
    edges = Q[tile == 1001]
    mixed = edges[rim[edges].any(1) & lid[edges].any(1)]
    line = np.unique(mixed[lid[mixed]])
    up = line[v[line, 1] < np.median(v[line, 1])]
    o = np.argsort(v[up, 0])
    x, y = v[up, 0][o], v[up, 1][o]
    k = np.polyfit(x - c[0], y, 4)
    h = np.polyval(k, v[:, 0] - c[0]) - v[:, 1]
    half = (x.max() - x.min()) / 2
    along = np.clip(1 - np.abs((v[:, 0] - (x.max() + x.min()) / 2) / half / 1.05) ** 4, 0, 1)
    groove = 0.0008 * np.exp(-(((h - 0.0034) / 0.0008) ** 2)) * along * lid
    v -= n * groove[:, None]
    print(side, 'rim verts', len(up), 'crease verts', (groove > 0.0002).sum())
np.save('work/vertices_final.npy', v)
print(
    'tiles', np.unique(tile, return_counts=True), 'uv range', U[tile == 1001].reshape(-1, 2).min(0), U[tile == 1001].reshape(-1, 2).max(0)
)
sel = tile == 1001
vu = np.zeros((len(v), 2))
vu[Q[sel].ravel()] = U[sel].reshape(-1, 2)
m = v[grp('hockey_mask')]
L, Rr = grp('left_cheek_region'), grp('right_cheek_region')
print('mirror check left', vu[L & in_skin].mean(0), 'right', vu[Rr & in_skin].mean(0))
np.savez(
    'work/tex/base.npz',
    v=v,
    Q=Q,
    U=U,
    tile=tile,
    brows=grp('left_brow_region') | grp('right_brow_region'),
    orbital=grp('left_orbital_region') | grp('right_orbital_region'),
    lips=d['lips'],
    sockets=grp('eye_sockets'),
    nose=grp('nose_region'),
    face=d['face'],
    teeth=grp('teeth'),
)
