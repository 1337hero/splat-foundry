"""blender -b -P body_human.py : adult anatomical body from MPFB, arms lowered -> work/body/human.npz (metres, z up, facing -y)"""

import bpy, numpy as np
from mathutils import Matrix, Vector
from bl_ext.blender_org.mpfb.services.humanservice import HumanService

o = HumanService.create_human(
    macro_detail_dict=dict(
        gender=0.0,
        age=0.55,
        muscle=0.62,
        weight=0.47,
        proportions=0.75,
        height=0.55,
        cupsize=0.5,
        firmness=0.6,
        race=dict(asian=0.0, caucasian=1.0, african=0.0),
    )
)
rig = HumanService.add_builtin_rig(o, 'game_engine')
bpy.context.view_layer.update()
print('BONES', [b.name for b in rig.data.bones if any(k in b.name.lower() for k in ('arm', 'clav', 'neck', 'head', 'spine', 'hand'))])


def swing(name, target):
    b = rig.pose.bones[name]
    bpy.context.view_layer.update()
    m = rig.matrix_world @ b.matrix
    way = ((rig.matrix_world @ b.tail) - (rig.matrix_world @ b.head)).normalized()
    q = way.rotation_difference(Vector(target).normalized())
    h = rig.matrix_world @ b.head
    b.matrix = rig.matrix_world.inverted() @ Matrix.Translation(h) @ q.to_matrix().to_4x4() @ Matrix.Translation(-h) @ m
    bpy.context.view_layer.update()


for side, s in (('l', 1), ('r', -1)):
    swing(f'upperarm_{side}', (s * 0.13, 0.03, -1))
    swing(f'lowerarm_{side}', (s * 0.06, -0.12, -1))
sub_ = o.modifiers.new('fine', 'SUBSURF')
sub_.levels = sub_.render_levels = 2
dep = bpy.context.evaluated_depsgraph_get()
keys = [(k.name, k.value) for k in (o.data.shape_keys.key_blocks if o.data.shape_keys else [])]
e = o.evaluated_get(dep)
me = e.to_mesh()
print('MODS', [m.type for m in o.modifiers], 'verts', len(me.vertices), 'orig', len(o.data.vertices), 'keys', len(keys))
v = np.array([(e.matrix_world @ p.co)[:] for p in me.vertices])
f = [tuple(p.vertices) for p in me.polygons]
assert all(len(q) == 4 for q in f) or print('non quads', sum(len(q) != 4 for q in f))
quads = np.array([q if len(q) == 4 else q + (q[-1],) for q in f])
names = [g.name for g in o.vertex_groups]
bones = {b.name for b in rig.data.bones}
W = np.zeros((len(v), len(names)), np.float32)
for i, p in enumerate(me.vertices):
    for g in p.groups:
        W[i, g.group] = g.weight
joints = {b.name: np.array([(rig.matrix_world @ b.head)[:], (rig.matrix_world @ b.tail)[:]]) for b in rig.pose.bones}
np.savez(
    'work/body/human.npz',
    v=v,
    q=quads,
    W=W,
    names=np.array(names),
    joint_names=np.array(list(joints)),
    joints=np.array(list(joints.values())),
)
print('BOUNDS', v.min(0).round(3), v.max(0).round(3))
print('GROUPS', [n for n in names if n not in bones][:60])
