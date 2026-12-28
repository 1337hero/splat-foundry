"""Path-trace the whole character: skin, eyes, body and hair.
blender -b -P render_character.py -- <albedo.npz> <rig.json> <size> <samples> <out_prefix> [yaw] [flags]
flags: raw (no denoising), gpu, no_hair, no_body, no_cornea, turn<first>,<step>,<total> (turntable), shots<first>,<step> (every camera in $CAMS)"""

import json, math, os, sys, bpy, numpy as np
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


def paint_attr(o, name, values):
    at = o.data.color_attributes.new(name, 'FLOAT_COLOR', 'POINT')
    at.data.foreach_set('color', values.astype(np.float32).ravel())


def node(t, kind, **sockets):
    n = t.nodes.new(kind)
    for k_, v_ in sockets.items():
        n.inputs[k_].default_value = v_
    return n


def attr(t, name):
    a_ = t.nodes.new('ShaderNodeAttribute')
    a_.attribute_name = name
    return a_


def grain(t, b, scale, dist, strength):
    ns = node(t, 'ShaderNodeTexNoise', Scale=scale)
    t.links.new(t.nodes.new('ShaderNodeTexCoord').outputs['Object'], ns.inputs['Vector'])
    u = node(t, 'ShaderNodeBump', Distance=dist, Strength=strength)
    t.links.new(ns.outputs[0], u.inputs['Height'])
    t.links.new(u.outputs[0], b.inputs['Normal'])
    return ns


def cam_attr(o, v):
    L_ = d['K']
    q_ = v[:, :2] / v[:, 2:] * L_[0] + L_[1:]
    at = o.data.attributes.new('cam', 'FLOAT_VECTOR', 'POINT')
    at.data.foreach_set('vector', np.stack([q_[:, 0] / N, 1 - q_[:, 1] / N, q_[:, 0] * 0], 1).astype(np.float32).ravel())


def times(t, a_, b_):
    v_ = t.nodes.new('ShaderNodeVectorMath')
    v_.operation = 'MULTIPLY'
    t.links.new(a_, v_.inputs[0])
    t.links.new(b_, v_.inputs[1])
    return v_.outputs[0]


def speckled(t, color):
    x_ = t.nodes.new('ShaderNodeTexImage')
    x_.image = bpy.data.images.get('speckle') or image('speckle', np.load('work/body/skin_detail.npy'))
    x_.extension = 'MIRROR'
    t.links.new(attr(t, 'cam').outputs['Vector'], x_.inputs['Vector'])
    return times(t, color, x_.outputs[0])


if 'no_body' not in extra:
    body = np.load('work/body/body.npz')
    paint = np.load('work/body/paint.npz')
    me = bpy.data.meshes.new('body')
    me.from_pydata((body['v'] * flip).tolist(), [], [list(dict.fromkeys(q_)) for q_ in body['q'].tolist()])
    me.shade_smooth()
    o = bpy.data.objects.new('body', me)
    s.collection.objects.link(o)
    one = np.ones((len(body['v']), 1))
    paint_attr(o, 'tone', np.hstack([paint['tone'], one]))
    paint_attr(o, 'dye', np.hstack([paint['dye'], body['cloth'][:, None]]))
    bm = material('body', 0.5, 0.5, 0.4)
    t = bm.node_tree
    b = t.nodes['Principled BSDF']
    t.links.new(speckled(t, attr(t, 'tone').outputs['Color']), b.inputs['Base Color'])
    grain(t, b, 900, 0.0001, 0.25)
    c = t.nodes.new('ShaderNodeBsdfPrincipled')
    c.inputs['Roughness'].default_value = 0.95
    c.inputs['Specular IOR Level'].default_value = 0.1
    c.inputs['Sheen Weight'].default_value = 0.1
    grain(t, c, 1100, 0.0004, 0.6)
    dye = attr(t, 'dye')
    fleck = node(t, 'ShaderNodeTexNoise', Scale=1.0)
    mp = t.nodes.new('ShaderNodeMapping')
    mp.inputs['Scale'].default_value = (420, 1300, 420)
    t.links.new(t.nodes.new('ShaderNodeTexCoord').outputs['Object'], mp.inputs['Vector'])
    t.links.new(mp.outputs[0], fleck.inputs['Vector'])
    rg = t.nodes.new('ShaderNodeMapRange')
    rg.inputs[1].default_value = 0.3
    rg.inputs[2].default_value = 0.7
    rg.inputs[3].default_value = 0.72
    rg.inputs[4].default_value = 1.28
    t.links.new(fleck.outputs[0], rg.inputs[0])
    mul = t.nodes.new('ShaderNodeVectorMath')
    mul.operation = 'MULTIPLY'
    t.links.new(dye.outputs['Color'], mul.inputs[0])
    t.links.new(rg.outputs[0], mul.inputs[1])
    t.links.new(mul.outputs[0], c.inputs['Base Color'])
    st = t.nodes.new('ShaderNodeMapRange')
    st.inputs[1].default_value = 0.4
    st.inputs[2].default_value = 0.6
    t.links.new(dye.outputs['Alpha'], st.inputs[0])
    mx = t.nodes.new('ShaderNodeMixShader')
    t.links.new(st.outputs[0], mx.inputs[0])
    t.links.new(b.outputs[0], mx.inputs[1])
    t.links.new(c.outputs[0], mx.inputs[2])
    t.links.new(mx.outputs[0], t.nodes['Material Output'].inputs[0])
    me.materials.append(bm)
    cam_attr(o, body['v'])
    sk = bpy.data.objects['skin']
    sk.data.vertices.foreach_set('co', (body['neck'] * flip).astype(np.float32).ravel())
    sk.data.update()
    paint_attr(
        sk,
        'face',
        np.hstack([paint['face'] * (1 - 0.72 * np.load('work/hair/groom.npz')['under'][:, None]), np.ones((len(paint['face']), 1))]),
    )
    cam_attr(sk, body['neck'])
    import bmesh

    bm_ = bmesh.new()
    bm_.from_mesh(sk.data)
    bm_.faces.ensure_lookup_table()
    layer_ = bm_.verts.layers.float_color.new('tone')
    for v_, c_ in zip(bm_.verts, np.hstack([paint['neck'], paint['low'][:, None]]).tolist()):
        v_[layer_] = c_
    bmesh.ops.delete(bm_, geom=[bm_.faces[i_] for i_ in np.flatnonzero(body['hidden'])], context='FACES_ONLY')
    bm_.to_mesh(sk.data)
    bm_.free()
    t = sm.node_tree
    b = t.nodes['Principled BSDF']
    at = attr(t, 'tone')
    mx = t.nodes.new('ShaderNodeMix')
    mx.data_type = 'RGBA'
    src_ = b.inputs['Base Color'].links[0].from_socket
    col_in = [q_ for q_ in mx.inputs if q_.type == 'RGBA']
    t.links.new(at.outputs['Alpha'], mx.inputs[0])
    t.links.new(times(t, src_, attr(t, 'face').outputs['Color']), col_in[0])
    t.links.new(speckled(t, at.outputs['Color']), col_in[1])
    t.links.new([q_ for q_ in mx.outputs if q_.type == 'RGBA'][0], b.inputs['Base Color'])
if 'no_body' not in extra:
    edge_y = body['neck'][np.unique(m['skin_q'][body['hidden']])][:, 1]
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    sk.select_set(True)
    bpy.context.view_layer.objects.active = sk
    bpy.ops.object.join()
    bm_ = bmesh.new()
    bm_.from_mesh(sk.data)
    rim = [e_ for e_ in bm_.edges if e_.is_boundary and min(v_.co.y for v_ in e_.verts) > -0.2 and max(v_.co.y for v_ in e_.verts) < -0.02]
    seen, loops = set(), []
    for e_ in rim:
        if e_ in seen:
            continue
        stack, part_ = [e_], []
        while stack:
            c_ = stack.pop()
            if c_ in seen:
                continue
            seen.add(c_)
            part_.append(c_)
            stack += [n_ for v_ in c_.verts for n_ in v_.link_edges if n_.is_boundary and n_ not in seen]
        loops.append(part_)
    loops = sorted(loops, key=len)[-2:]
    print('SEAM loops', [len(q_) for q_ in loops])
    res = bmesh.ops.bridge_loops(bm_, edges=loops[0] + loops[1])
    for f_ in res['faces']:
        f_.material_index = 1
        f_.smooth = True
    print('SEAM faces', len(res['faces']))
    ring = {v_ for f_ in res['faces'] for v_ in f_.verts}
    for _ in range(3):
        ring |= {e_.other_vert(v_) for v_ in ring for e_ in v_.link_edges}
    ring = list(ring)
    bmesh.ops.remove_doubles(bm_, verts=ring, dist=0.0004)
    ring = [v_ for v_ in ring if v_.is_valid]
    for _ in range(12):
        bmesh.ops.smooth_vert(bm_, verts=ring, factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bmesh.ops.recalc_face_normals(bm_, faces=bm_.faces)
    bm_.to_mesh(sk.data)
    bm_.free()
h = np.load('work/hair/strands.npz')
radius = {0: 0.000036, 1: 0.00004, 2: 0.000026, 3: 0.00004}
look = json.load(open('configs/hair_look.json'))


def strands(name, p, r, mat, shade):
    c = bpy.data.hair_curves.new(name)
    c.add_curves([p.shape[1]] * len(p))
    c.attributes['position'].data.foreach_set('vector', (p * flip).astype(np.float32).ravel())
    a = c.attributes.get('radius') or c.attributes.new('radius', 'FLOAT', 'POINT')
    a.data.foreach_set('value', np.broadcast_to(r * np.linspace(1, 0.06, p.shape[1]) ** 0.6, p.shape[:2]).astype(np.float32).ravel())
    sh = c.attributes.new('shade', 'FLOAT', 'CURVE')
    sh.data.foreach_set('value', shade)
    c.materials.append(mat)
    o = bpy.data.objects.new(name, c)
    s.collection.objects.link(o)
    return o


def fibre(name, k):
    m_ = bpy.data.materials.new(name)
    m_.use_nodes = True
    t = m_.node_tree
    b = t.nodes.new('ShaderNodeBsdfHairPrincipled')
    b.parametrization = 'MELANIN'
    i = b.inputs
    i['Melanin'].default_value = k['melanin']
    i['Melanin Redness'].default_value = k['redness']
    i['Roughness'].default_value = k['rough']
    i['Radial Roughness'].default_value = k['radial']
    i['Coat'].default_value = k.get('coat', 0)
    i['IOR'].default_value = k.get('ior', 1.55)
    i['Random Color'].default_value = k.get('vary', 0.2)
    i['Random Roughness'].default_value = 0.15
    i['Tint'].default_value = (*k.get('tint', (1, 1, 1)), 1)
    t.links.new(b.outputs[0], t.nodes['Material Output'].inputs[0])
    if k.get('contrast'):
        at = t.nodes.new('ShaderNodeAttribute')
        at.attribute_name = 'shade'
        mr = t.nodes.new('ShaderNodeMapRange')
        mr.inputs[1].default_value = -0.6
        mr.inputs[2].default_value = 0.6
        mr.inputs[3].default_value = min(0.99, k['melanin'] + k['contrast'])
        mr.inputs[4].default_value = k['melanin'] - k['contrast']
        t.links.new(at.outputs['Fac'], mr.inputs[0])
        t.links.new(mr.outputs[0], i['Melanin'])
    if k.get('tips'):
        hi_ = t.nodes.new('ShaderNodeHairInfo')
        mr2 = t.nodes.new('ShaderNodeMapRange')
        mr2.inputs[1].default_value = 0.35
        mr2.inputs[4].default_value = k['tips']
        t.links.new(hi_.outputs['Intercept'], mr2.inputs[0])
        sb = t.nodes.new('ShaderNodeMath')
        sb.operation = 'SUBTRACT'
        t.links.new(mr.outputs[0], sb.inputs[0])
        t.links.new(mr2.outputs[0], sb.inputs[1])
        t.links.new(sb.outputs[0], i['Melanin'])
    return m_


if 'no_hair' not in extra:
    for k, n_ in ((0, 'hair'), (1, 'loose'), (2, 'brow'), (3, 'lash')):
        strands(
            n_,
            h['p'][h['kind'] == k],
            radius[k],
            fibre(n_, look['lash' if k == 3 else 'brow' if k == 2 else 'hair']),
            h['shade'][h['kind'] == k],
        )
s.render.hair_type = 'STRAND'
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
if 'gpu' in extra:
    cp = bpy.context.preferences.addons['cycles'].preferences
    cp.compute_device_type = os.environ.get('CYCLES_DEVICE', 'HIP')
    cp.get_devices()
    s.cycles.device = 'GPU'
    for dv in cp.devices:
        dv.use = dv.type == cp.compute_device_type
s.cycles.samples = int(samples)
s.cycles.use_denoising = 'raw' not in extra
s.cycles.denoising_input_passes = 'RGB_ALBEDO_NORMAL' if 'no_cornea' in extra else 'RGB'
s.cycles.max_bounces = 12
s.cycles.transparent_max_bounces = 32
s.render.threads_mode = 'FIXED'
s.render.threads = 24 if 'fast' in extra else 9
s.render.resolution_x = s.render.resolution_y = int(size)
s.render.film_transparent = True
s.view_settings.view_transform = 'Standard'
s.render.image_settings.file_format = 'OPEN_EXR'
s.render.image_settings.color_mode = 'RGBA'
s.render.image_settings.color_depth = '32'
shots = [x[5:] for x in extra if x.startswith('shots')]
if shots:
    first_, step_ = map(int, shots[0].split(','))
    plan = json.load(open(os.environ.get('CAMS', 'work/splat/cameras.json')))
    s.render.image_settings.color_depth = '16'
    s.render.use_persistent_data = True
    s.cycles.use_adaptive_sampling = False
    for i_ in range(first_, len(plan), step_):
        c_ = plan[i_]
        dst = f"{out}_{i_:03d}.exr"
        if os.path.exists(dst):
            continue
        co.matrix_world = Matrix(c_['c2w'])
        cam.lens = c_['f'] / int(size) * 36
        cam.shift_x = cam.shift_y = 0
        s.cycles.seed = i_
        s.render.filepath = dst
        bpy.ops.render.render(write_still=True)
    sys.exit()
turn = [x[4:] for x in extra if x.startswith('turn')]
if turn:
    first_, step_, total = map(int, turn[0].split(','))
    s.render.image_settings.color_depth = '16'
    s.render.use_persistent_data = True
    for i_ in range(first_, total, step_):
        co.matrix_world = Matrix.Translation(pivot) @ Matrix.Rotation(2 * math.pi * i_ / total, 4, 'Y') @ Matrix.Translation(-pivot)
        s.render.filepath = f'{out}_{i_:03d}.exr'
        bpy.ops.render.render(write_still=True)
    sys.exit()
s.render.filepath = out + '.exr'
bpy.ops.render.render(write_still=True)
im = bpy.data.images.load(out + '.exr')
a = np.empty(int(size) ** 2 * 4, np.float32)
im.pixels.foreach_get(a)
np.save(out + '.npy', a.reshape(int(size), int(size), 4)[::-1])
