"""blender -b -P grey_render.py -- <scene.npz> <name>"""

import sys, bpy, numpy as np

scene_path, name = sys.argv[sys.argv.index('--') + 1 :]
d = np.load(scene_path)
i = list(d['names']).index(name)
N = 1408
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
v = d['vertices'][i] * [1, -1, -1]
mesh = bpy.data.meshes.new('head')
mesh.from_pydata(v.tolist(), [], d['quads'].tolist())
mesh.shade_smooth()
head = bpy.data.objects.new('head', mesh)
s.collection.objects.link(head)
head.modifiers.new('sub', 'SUBSURF').render_levels = 1


def clay(label, value):
    m = bpy.data.materials.new(label)
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (value, value, value, 1)
    b.inputs['Roughness'].default_value = 0.6
    mesh.materials.append(m)


clay('skin', 0.4)
clay('eye', 0.65)
eye = d['eyes'][d['quads']].all(1)
mesh.polygons.foreach_set('material_index', eye.astype(np.int32))
f, cx, cy = d['K'][i]
cam = bpy.data.cameras.new('cam')
cam.sensor_width = 36
cam.lens = f / N * 36
cam.shift_x = (N / 2 - cx) / N
cam.shift_y = (cy - N / 2) / N
cam.clip_start = 0.01
s.camera = bpy.data.objects.new('cam', cam)
s.collection.objects.link(s.camera)
from mathutils import Vector

centre = Vector(v[d['eyes']].mean(0))


def lamp(offset, size, watts):
    l = bpy.data.lights.new('l', 'AREA')
    l.size = size
    l.energy = watts
    o = bpy.data.objects.new('l', l)
    o.location = centre + Vector(offset)
    o.rotation_euler = (-Vector(offset)).to_track_quat('-Z', 'Y').to_euler()
    s.collection.objects.link(o)


lamp((-0.7, 0.7, 0.9), 0.5, 14)
lamp((1, 0.1, 0.8), 1.0, 4)
w = bpy.data.worlds.new('w')
s.world = w
w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (0.12, 0.12, 0.12, 1)
s.render.engine = 'CYCLES'
s.cycles.samples = 16
s.cycles.use_denoising = True
s.render.threads_mode = 'FIXED'
s.render.threads = 6
s.render.resolution_x = s.render.resolution_y = N
s.render.film_transparent = True
s.view_settings.view_transform = 'Standard'
s.render.filepath = f'{scene_path.rsplit("/", 1)[0]}/{name}_grey.png'
bpy.ops.render.render(write_still=True)
