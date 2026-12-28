"""Render the plain-skin head in s11's camera.
basis: blender -b -P light_render.py -- basis <size> <samples> <out_dir> <light,light,...>   one EXR per unit light
final: blender -b -P light_render.py -- final <size> <samples> <out.exr> <lights.json> [hide_hair]"""

import json, math, os, sys, bpy, numpy as np
from mathutils import Vector

mode, size, samples, out, spec = sys.argv[sys.argv.index('--') + 1 :][:5]
d = np.load('work/light_scene.npz')
N = 1408
flip = np.array([1, -1, -1])
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
v = (np.load(os.environ['VERTICES']) if 'VERTICES' in os.environ else d['vertices']) * flip
SKIN = (0.46, 0.27, 0.19)


def material(name, color, rough, sss=0.0, specular=0.5):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF'].inputs
    b['Base Color'].default_value = (*color, 1)
    b['Roughness'].default_value = rough
    b['Subsurface Weight'].default_value = sss
    b['Subsurface Radius'].default_value = (1, 0.35, 0.2)
    b['Subsurface Scale'].default_value = 0.004
    b['Specular IOR Level'].default_value = specular
    return m


mesh = bpy.data.meshes.new('head')
mesh.from_pydata(v.tolist(), [], d['quads'].tolist())
mesh.shade_smooth()
mesh.materials.append(material('skin', SKIN, *json.loads(os.getenv('SKIN_SURFACE', '[0.5, 0.6, 0.4]'))))
mesh.materials.append(material('eye', (0.6, 0.6, 0.6), 0.1))
mesh.polygons.foreach_set('material_index', d['eyes'][d['quads']].all(1).astype(np.int32))
head = bpy.data.objects.new('head', mesh)
s.collection.objects.link(head)
head.modifiers.new('sub', 'SUBSURF').render_levels = 1


def cloud(name, points, radius, mat):
    c = bpy.data.pointclouds.new(name) if hasattr(bpy.data.pointclouds, 'new') else None
    c.resize(len(points))
    c.attributes['position'].data.foreach_set('vector', (points * flip).astype(np.float32).ravel())
    r = c.attributes.get('radius') or c.attributes.new('radius', 'FLOAT', 'POINT')
    r.data.foreach_set('value', radius.astype(np.float32))
    c.materials.append(mat)
    o = bpy.data.objects.new(name, c)
    s.collection.objects.link(o)
    return o


hair = cloud('hair', d['hair'], d['hair_r'], material('hair', (0.022, 0.014, 0.011), 0.45))
f, cx, cy = d['K']
cam = bpy.data.cameras.new('c')
cam.sensor_width = 36
cam.lens = f / N * 36
cam.shift_x = (N / 2 - cx) / N
cam.shift_y = (cy - N / 2) / N
cam.clip_start = 0.01
s.camera = bpy.data.objects.new('c', cam)
s.collection.objects.link(s.camera)
centre = Vector(v[d['face']].mean(0))
world = bpy.data.worlds.new('w')
s.world = world
world.use_nodes = True
sky = world.node_tree.nodes['Background'].inputs


def area(az, el, width, power, distance=1.5, color=(1, 1, 1)):
    az, el = math.radians(az), math.radians(el)
    way = Vector((math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)))
    l = bpy.data.lights.new('l', 'AREA')
    l.shape = 'DISK'
    l.size = width
    l.energy = power
    l.color = color
    o = bpy.data.objects.new('l', l)
    o.location = centre + way * distance
    o.rotation_euler = way.to_track_quat('Z', 'Y').to_euler()
    s.collection.objects.link(o)
    return o


def ambient(strength, color=(1, 1, 1)):
    sky[0].default_value = (*color, 1)
    sky[1].default_value = strength


s.render.engine = 'CYCLES'
s.cycles.samples = int(samples)
s.cycles.use_denoising = True
s.cycles.max_bounces = 6
s.render.threads_mode = 'FIXED'
s.render.threads = 7
s.render.resolution_x = s.render.resolution_y = int(size)
s.render.film_transparent = True
s.view_settings.view_transform = 'Standard'
s.render.use_persistent_data = True
s.render.image_settings.file_format = 'OPEN_EXR'
s.render.image_settings.color_mode = 'RGBA'
s.render.image_settings.color_depth = '32'


def shoot(path):
    s.render.filepath = path
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(path)
    w = im.size[0]
    a = np.empty(w * w * 4, np.float32)
    im.pixels.foreach_get(a)
    np.save(path[:-4] + '.npy', a.reshape(w, w, 4)[::-1])
    bpy.data.images.remove(im)


if mode == 'basis':
    for item in spec.split(','):
        ambient(0)
        lamp = None
        if item == 'amb':
            ambient(1)
        else:
            az, el, width = (float(x) for x in item.split('_'))
            lamp = area(az, el, width, 50)
        shoot(f'{out}/{item}.exr')
        if lamp:
            bpy.data.objects.remove(lamp)
else:
    rig = json.load(open(spec))
    ambient(rig['ambient'], rig.get('ambient_color', (1, 1, 1)))
    hair.hide_render = 'hide_hair' in sys.argv
    for l in rig['lights']:
        area(l['az'], l['el'], l['size'], l['power'], color=l.get('color', (1, 1, 1)))
    shoot(out)
