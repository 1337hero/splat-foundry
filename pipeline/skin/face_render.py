"""blender -b -P face_render.py -- <albedo.npz|black> <rig.json> <size> <samples> <out_prefix> [camera_yaw] [show_hair]"""

import json, math, sys, bpy, numpy as np
from mathutils import Matrix, Vector

tex, rigpath, size, samples, out = sys.argv[sys.argv.index('--') + 1 :][:5]
extra = sys.argv[sys.argv.index('--') + 6 :]
yaw = float(extra[0]) if extra else 0.0
N = 1408
flip = np.array([1, -1, -1])
d = np.load('work/light_scene.npz')
m = np.load('work/tex/sub.npz')
rig = json.load(open(rigpath))
A = None if tex == 'black' else np.load(tex)
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene


def image(name, a):
    h, w = a.shape[:2]
    im = bpy.data.images.new(name, w, h, float_buffer=True, is_data=True)
    im.pixels.foreach_set(np.concatenate([a, np.ones((h, w, 1))], 2)[::-1].astype(np.float32).ravel())
    im.pack()
    return im


def material(name, rough, sss, specular, albedo=None, color=(0, 0, 0)):
    k = bpy.data.materials.new(name)
    k.use_nodes = True
    t = k.node_tree
    b = t.nodes['Principled BSDF']
    i = b.inputs
    i['Base Color'].default_value = (*color, 1)
    i['Roughness'].default_value = rough
    i['Subsurface Weight'].default_value = sss
    i['Subsurface Radius'].default_value = (1, 0.35, 0.2)
    i['Subsurface Scale'].default_value = 0.0018
    i['Specular IOR Level'].default_value = specular
    if albedo is not None:
        x = t.nodes.new('ShaderNodeTexImage')
        x.image = image(name, albedo)
        x.extension = 'EXTEND'
        t.links.new(x.outputs[0], i['Base Color'])
    return k


def clear(name):
    k = bpy.data.materials.new(name)
    k.use_nodes = True
    t = k.node_tree
    n = t.nodes
    mix = n.new('ShaderNodeMixShader')
    fr = n.new('ShaderNodeFresnel')
    fr.inputs['IOR'].default_value = 1.376
    gl = n.new('ShaderNodeBsdfGlossy')
    gl.inputs['Roughness'].default_value = 0.03
    ge = n.new('ShaderNodeNewGeometry')
    mu = n.new('ShaderNodeMath')
    mu.operation = 'MULTIPLY_ADD'
    mu.inputs[2].default_value = 0
    inv = n.new('ShaderNodeMath')
    inv.operation = 'SUBTRACT'
    inv.inputs[0].default_value = 1
    t.links.new(ge.outputs['Backfacing'], inv.inputs[1])
    t.links.new(inv.outputs[0], mu.inputs[0])
    t.links.new(fr.outputs[0], mu.inputs[1])
    t.links.new(mu.outputs[0], mix.inputs[0])
    t.links.new(n.new('ShaderNodeBsdfTransparent').outputs[0], mix.inputs[1])
    t.links.new(gl.outputs[0], mix.inputs[2])
    t.links.new(mix.outputs[0], n['Material Output'].inputs[0])
    return k


def part(name, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata((m[name + '_v'] * flip).tolist(), [], m[name + '_q'].tolist())
    me.shade_smooth()
    uv = me.uv_layers.new()
    uv.data.foreach_set('uv', m[name + '_uv'].ravel())
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    s.collection.objects.link(o)
    return o


sm = material('skin', 0.5, 0.5, 0.4, None if A is None else A['skin'])
part('skin', sm)
if A is not None and 'shine' in A:
    t = sm.node_tree
    b = t.nodes['Principled BSDF']
    x = t.nodes.new('ShaderNodeTexImage')
    x.image = image('shine', np.repeat(A['shine'][..., None], 3, 2))
    sp = t.nodes.new('ShaderNodeSeparateColor')
    t.links.new(x.outputs[0], sp.inputs[0])
    for sock, lo, hi in (('Specular IOR Level', 0.4, 0.75), ('Roughness', 0.5, 0.4)):
        r = t.nodes.new('ShaderNodeMapRange')
        r.inputs[3].default_value = lo
        r.inputs[4].default_value = hi
        t.links.new(sp.outputs[0], r.inputs[0])
        t.links.new(r.outputs[0], b.inputs[sock])
    p = t.nodes.new('ShaderNodeTexImage')
    p.image = image('pores', np.repeat(A['pores'][..., None], 3, 2))
    q = t.nodes.new('ShaderNodeSeparateColor')
    t.links.new(p.outputs[0], q.inputs[0])
    u = t.nodes.new('ShaderNodeBump')
    u.inputs['Strength'].default_value = 0.5
    u.inputs['Distance'].default_value = 0.0001
    t.links.new(q.outputs[0], u.inputs['Height'])
    t.links.new(u.outputs[0], b.inputs['Normal'])
for e in ('left_eye', 'right_eye'):
    part(e, material(e, 0.5, 0.1, 0.1, None if A is None else A[e]))
    c = clear(e + 'c')
    part(e.replace('eye', 'cornea'), c).visible_shadow = False
hm = material('hair', 0.45, 0, 0.5, color=(0.022, 0.014, 0.011))
pc = bpy.data.pointclouds.new('hair')
pc.resize(len(d['hair']))
pc.attributes['position'].data.foreach_set('vector', (d['hair'] * flip).astype(np.float32).ravel())
r = pc.attributes.get('radius') or pc.attributes.new('radius', 'FLOAT', 'POINT')
r.data.foreach_set('value', d['hair_r'].astype(np.float32))
pc.materials.append(hm)
ho = bpy.data.objects.new('hair', pc)
s.collection.objects.link(ho)
ho.visible_camera = 'show_hair' in extra
ho.hide_render = 'no_hair' in extra
if 'no_cornea' in extra:
    [bpy.data.objects.remove(o) for o in list(s.objects) if 'cornea' in o.name]
centre = Vector((d['vertices'][d['face']] * flip).mean(0))
f, cx, cy = d['K']
cam = bpy.data.cameras.new('c')
cam.sensor_width = 36
cam.lens = f / N * 36
cam.shift_x = (N / 2 - cx) / N
cam.shift_y = (cy - N / 2) / N
cam.clip_start = 0.01
co = bpy.data.objects.new('c', cam)
s.collection.objects.link(co)
s.camera = co
pivot = centre + Vector((0, 0, -0.06))
co.matrix_world = Matrix.Translation(pivot) @ Matrix.Rotation(math.radians(yaw), 4, 'Y') @ Matrix.Translation(-pivot)
w = bpy.data.worlds.new('w')
s.world = w
w.use_nodes = True
sky = w.node_tree.nodes['Background'].inputs
sky[0].default_value = (*rig.get('ambient_color', (1, 1, 1)), 1)
sky[1].default_value = rig['ambient']
for l in rig['lights']:
    az, el = math.radians(l['az']), math.radians(l['el'])
    way = Vector((math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)))
    k = bpy.data.lights.new('l', 'AREA')
    k.shape = 'DISK'
    k.size = l['size']
    k.energy = l['power']
    k.color = l.get('color', (1, 1, 1))
    o = bpy.data.objects.new('l', k)
    o.location = centre + way * 1.5
    o.rotation_euler = way.to_track_quat('Z', 'Y').to_euler()
    s.collection.objects.link(o)
s.render.engine = 'CYCLES'
s.cycles.samples = int(samples)
s.cycles.use_denoising = 'raw' not in extra
s.cycles.denoising_input_passes = 'RGB_ALBEDO_NORMAL' if 'no_cornea' in extra else 'RGB'
s.cycles.max_bounces = 8
s.render.threads_mode = 'FIXED'
s.render.threads = 24 if 'fast' in extra else 9
s.render.resolution_x = s.render.resolution_y = int(size)
s.render.film_transparent = True
s.view_settings.view_transform = 'Standard'
s.render.image_settings.file_format = 'OPEN_EXR'
s.render.image_settings.color_mode = 'RGBA'
s.render.image_settings.color_depth = '32'
s.render.filepath = out + '.exr'
bpy.ops.render.render(write_still=True)
im = bpy.data.images.load(out + '.exr')
a = np.empty(int(size) ** 2 * 4, np.float32)
im.pixels.foreach_get(a)
np.save(out + '.npy', a.reshape(int(size), int(size), 4)[::-1])
