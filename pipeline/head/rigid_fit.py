"""One head, one expression, exact splat cameras; s11 gets its own pose and field of view.
usage: rigid_fit.py <detections.pkl> <cams.json> <warm_start.npz> <out.npz> [steps] [identity_prior] [start_fov]"""

import json, pickle, sys, time
import jax, jax.numpy as jnp, numpy as np, optax
from gnm.prediction import gnm_loader
from gnm.shape import gnm_jax, gnm_numpy

detections, cams_path, warm_path, out_path = sys.argv[1:5]
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 1200
prior = float(sys.argv[6]) if len(sys.argv) > 6 else 0.01
start_fov = float(sys.argv[7]) if len(sys.argv) > 7 else 21.0
YAW = {'b_front': 0.0, 'c_q35': 35.0, 'd_profile': 90.0}
ORBIT, SIZE, ROBUST_PX = 7.4599, 1408, 12.0

observed, _ = pickle.load(open(detections, 'rb'))
warm = np.load(warm_path)
names = [n.rsplit('.', 1)[0] for n in warm['names']]
points = jnp.asarray(observed.landmarks.points)[0, :, 0]
weights = jnp.asarray(observed.landmarks.weights)[0, :, 0]
apply_landmarks = observed.landmarks.correspondences.apply
gnm = gnm_jax.GNM.from_gnm(
    gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
)
assert np.allclose(warm['W'][0, :, 0], np.eye(4)), 'world must equal camera space'


def facing(vertices):
    t = np.asarray(gnm.triangles)
    face = np.cross(vertices[t[:, 1]] - vertices[t[:, 0]], vertices[t[:, 2]] - vertices[t[:, 0]])
    normal = np.zeros_like(vertices)
    for c in range(3):
        np.add.at(normal, t[:, c], face)
    normal, at = np.asarray(apply_landmarks(jnp.asarray(normal))), np.asarray(apply_landmarks(jnp.asarray(vertices)))
    return -(normal * at).sum(1) / np.linalg.norm(normal, axis=1) / np.linalg.norm(at, axis=1)


visible = np.stack([facing(warm['vertices'][0, i, 0]) for i in range(len(names))]) > 0.0
print('visible landmarks', dict(zip(names, visible.sum(1).tolist())))
weights = weights * visible


def view(yaw):
    a = np.radians(yaw)
    back, right = np.array([np.sin(a), 0, np.cos(a)]), np.array([np.cos(a), 0, -np.sin(a)])
    return np.stack([right, np.cross(right, back), -back])


relative = {n: jnp.asarray(view(y) @ view(0).T, jnp.float32) for n, y in YAW.items()}
K = json.load(open(cams_path))


def position(p, who):
    if who == 'splat':
        return p['pos_splat'] * jnp.exp(p['log_orbit'] - start['log_orbit'])
    return p['pos_s11'] * jnp.array([1, 1, 0]) + p['pos_s11'] * jnp.array([0, 0, 1]) * jnp.exp(p['log_focal'] - start['log_focal'])


def head(p, who):
    bind = gnm.vertex_positions_bind_pose(p['identity'], p['expression'])
    return gnm.vertex_positions_world(
        bind + gnm.compute_pose_correctives(p[f'rot_{who}']),
        gnm.joint_positions_bind_pose(p['identity']),
        p[f'rot_{who}'],
        position(p, who),
    )


def camera_space(p):
    splat, orbit = head(p, 'splat'), jnp.array([0, 0, 1.0]) * jnp.exp(p['log_orbit'])
    return {n: head(p, 's11') if n == 'a_s11' else (splat - orbit) @ relative[n].T + orbit for n in names}


def intrinsics(p, n):
    return jnp.array([jnp.exp(p['log_focal']), SIZE / 2, SIZE / 2]) if n == 'a_s11' else jnp.asarray(K[n])


def project(x, k):
    return x[:, :2] / x[:, 2:] * k[0] + k[1:]


def residuals(p):
    space = camera_space(p)
    return jnp.stack(
        [jnp.linalg.norm(project(apply_landmarks(space[n]), intrinsics(p, n)) - points[i] + 1e-6, axis=-1) for i, n in enumerate(names)]
    )


def loss(p, robust=ROBUST_PX):
    r2 = residuals(p) ** 2
    fit = (weights * r2 / (1 + r2 / robust**2)).sum(1) / weights.sum(1)
    pose = sum((p[f'rot_{w}'][1:] ** 2).sum() for w in ('splat', 's11'))
    return fit.mean() + prior * (p['identity'] ** 2).sum() + prior * (p['expression'] ** 2).sum() + 5 * pose


front = names.index('b_front')
focal = SIZE / 2 / np.tan(np.radians(start_fov) / 2)
s11_pos = warm['translation'][0, 0, 0] * np.array([1, 1, 1.0])
s11_pos[2] *= focal / warm['K'][0, 0, 0, 0, 0]
depth = warm['vertices'][0, front, 0][:, 2].mean()
start = dict(
    identity=warm['identity'].reshape(-1),
    expression=warm['expression'][0, front, 0],
    rot_splat=warm['rotations'][0, front, 0],
    pos_splat=warm['translation'][0, front, 0],
    rot_s11=warm['rotations'][0, 0, 0],
    pos_s11=s11_pos,
    log_orbit=np.log(depth),
    log_focal=np.log(focal),
)
params = {k: jnp.asarray(v, jnp.float32) for k, v in start.items()}
rate = optax.warmup_cosine_decay_schedule(1e-3, 2e-2, steps // 20, steps, 1e-4)
slow = {'pos_splat': 0.1, 'pos_s11': 0.1, 'log_orbit': 0.2, 'log_focal': 2.0}
opt = optax.adam(rate)


@jax.jit
def run(p):
    def step(carry, robust):
        p, s = carry
        value, g = jax.value_and_grad(loss)(p, robust)
        u, s = opt.update(g, s, p)
        return (optax.apply_updates(p, {k: x * slow.get(k, 1.0) for k, x in u.items()}), s), value

    return jax.lax.scan(step, (p, opt.init(p)), jnp.geomspace(120.0, ROBUST_PX, steps))


t = time.time()
(params, _), history = run(params)
r, w = np.asarray(residuals(params)), np.asarray(weights)
fov = np.degrees(2 * np.arctan(SIZE / 2 / np.exp(float(params['log_focal']))))
print(
    f'{out_path}: loss {float(history[0]):.2f} -> {float(history[-1]):.2f}, s11 fov {fov:.1f}, orbit {np.exp(float(params["log_orbit"])):.2f} m, |id| {np.abs(params["identity"]).mean():.2f}, {time.time() - t:.0f}s'
)
for i, n in enumerate(names):
    print(
        f'  {n}: weighted mean {(r[i] * w[i]).sum() / w[i].sum():.2f}px, median {np.median(r[i][w[i] > 0]):.2f}, p95 {np.percentile(r[i][w[i] > 0], 95):.2f}'
    )
space = camera_space(params)
np.savez(
    out_path,
    names=names,
    vertices=np.stack([space[n] for n in names]),
    K=np.stack([intrinsics(params, n) for n in names]),
    triangles=np.asarray(gnm.triangles),
    points=points,
    weights=w,
    fitted=np.stack([project(apply_landmarks(space[n]), intrinsics(params, n)) for n in names]),
    **params,
)
