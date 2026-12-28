import bpy, numpy as np

d = np.load('work/tex/base.npz')
out = {}
off = {1001: 0, 1002: 1, 1003: 2, 1004: 3, 1005: 4}
for name, t in dict(skin=1001, left_eye=1002, left_cornea=1003, right_eye=1004, right_cornea=1005).items():
    s = d['tile'] == t
    q = d['Q'][s]
    ids, inv = np.unique(q, return_inverse=True)
    me = bpy.data.meshes.new(name)
    me.from_pydata(d['v'][ids].tolist(), [], inv.reshape(-1, 4).tolist())
    uv = me.uv_layers.new()
    w = d['U'][s].copy()
    w[..., 0] -= off[t]
    uv.data.foreach_set('uv', w.reshape(-1).astype(np.float32))
    for a in ('brows', 'orbital', 'lips', 'sockets', 'nose', 'face'):
        at = me.attributes.new(a, 'FLOAT', 'POINT')
        at.data.foreach_set('value', d[a][ids].astype(np.float32))
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    m = o.modifiers.new('s', 'SUBSURF')
    m.levels = m.render_levels = 2
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    nv, nf = len(e.vertices), len(e.polygons)
    x = np.empty(nv * 3, np.float32)
    e.vertices.foreach_get('co', x)
    f = np.empty(nf * 4, np.int32)
    e.loops.foreach_get('vertex_index', f)
    u = np.empty(nf * 8, np.float32)
    e.uv_layers[0].data.foreach_get('uv', u)
    out[name + '_v'], out[name + '_q'], out[name + '_uv'] = x.reshape(-1, 3), f.reshape(-1, 4), u.reshape(-1, 4, 2)
    if name == 'skin':
        for a in ('brows', 'orbital', 'lips', 'sockets', 'nose', 'face'):
            b = np.empty(nv, np.float32)
            e.attributes[a].data.foreach_get('value', b)
            out['mask_' + a] = b
    print(name, nv, nf)
np.savez('work/tex/sub.npz', **out)
