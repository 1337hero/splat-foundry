"""blender -b -P body_clay.py -- <npz> <out> : quick shaded check of the dressed bust plus her head"""

import bpy, sys, numpy as np, math
from mathutils import Matrix, Vector

src, out = sys.argv[sys.argv.index('--') + 1 :][:2]
B = np.load(src)
H = np.load('work/tex/sub.npz')
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
F = np.array([1, -1, -1])


def mesh(n, v, q, c):
    me = bpy.data.meshes.new(n)
    me.from_pydata((v * F).tolist(), [], q.tolist())
    [setattr(p, 'use_smooth', True) for p in me.polygons]
    o = bpy.data.objects.new(n, me)
    s.collection.objects.link(o)
    a = me.color_attributes.new('c', 'FLOAT_COLOR', 'POINT')
    a.data.foreach_set('color', np.hstack([c, np.ones((len(c), 1))]).astype(np.float32).ravel())
    return o


cl = B['cloth'][:, None] if 'cloth' in B else (B['arm'][:, None] < 0.5) * 1.0
mesh('b', B['v'], B['q'], np.array([0.62, 0.5, 0.42]) * (1 - cl) + np.array([0.2, 0.21, 0.23]) * cl)
hq = H['skin_q']
hv = H['skin_v']
mesh('h', hv, hq[~B['hidden']] if 'hidden' in B else hq[(hv[hq][:, :, 1] < 0.05).all(1)], np.tile([0.62, 0.5, 0.42], (len(hv), 1)))
s.render.engine = 'BLENDER_WORKBENCH'
sh = s.display.shading
sh.light = 'STUDIO'
sh.color_type = 'VERTEX'
sh.show_cavity = True
s.render.resolution_x = s.render.resolution_y = 700
s.render.film_transparent = False
cam = bpy.data.cameras.new('c')
cam.lens = 85
co = bpy.data.objects.new('c', cam)
s.collection.objects.link(co)
s.camera = co
t = Vector((0.012, -0.12, -1.6))
for i, (y, p) in enumerate(((0, 0), (45, 5), (90, 5), (180, 5), (225, 20), (20, 50))):
    a, b = map(math.radians, (y, p))
    back = Vector((math.sin(a) * math.cos(b), math.sin(b), math.cos(a) * math.cos(b)))
    right = Vector((math.cos(a), 0, -math.sin(a)))
    up = back.cross(right)
    m = Matrix((right, up, back)).transposed().to_4x4()
    m.translation = t + back * 1.9
    co.matrix_world = m
    s.render.filepath = f'{out}_{i}.png'
    bpy.ops.render.render(write_still=True)
