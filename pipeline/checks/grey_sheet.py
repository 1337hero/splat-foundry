import sys, numpy as np, cv2

D = 'work/grey/'
d = np.load(D + 'scene.npz')
names = list(d['names'])
cols = [
    ('a_s11', 's11 (target)'),
    ('b_front', 'splat front'),
    ('c_q35', 'splat 35'),
    ('held_60', 'splat 60 (not used in fit)'),
    ('d_profile', 'splat profile'),
]
T, q = d['triangles'], d['quads']
W = 620


def rims(v):
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    tri = np.tile(np.arange(len(T)), 3)
    n = np.cross(v[T[:, 1]] - v[T[:, 0]], v[T[:, 2]] - v[T[:, 0]])
    front = (n * v[T].mean(1)).sum(1) < 0
    lids = d['sockets'][T].all(1).astype(int)
    lips = (d['upper_lip'][T].all(1) & d['skin'][T].all(1)) * 1 + (d['lower_lip'][T].all(1) & d['skin'][T].all(1)) * 2
    key = np.sort(e, 1)
    o = np.lexsort(key.T)
    key, tri = key[o], tri[o]
    same = (key[1:] == key[:-1]).all(1)
    a, b = tri[:-1][same], tri[1:][same]
    k = key[1:][same]
    edge = ((lids[a] != lids[b]) | (lips[a] != lips[b])) & (front[a] & front[b])
    return k[edge]


rows = [[], [], []]
for n, label in cols:
    i = names.index(n)
    v, (f, cx, cy) = d['vertices'][i], d['K'][i]
    p = v[:, :2] / v[:, 2:] * f + [cx, cy]
    ref = cv2.imread(f'work/fitset/{n}.png') if not n.startswith('held') else cv2.imread(D + n + '_ref.png')
    g = cv2.imread(D + n + '_grey.png', -1).astype(float)
    a = g[:, :, 3:] / 255
    grey = (g[:, :, :3] * a + 45 * (1 - a)).astype(np.uint8)
    line = ref.copy()
    cs, _ = cv2.findContours((a[:, :, 0] > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    th = 3 if n == 'a_s11' else 4
    cv2.drawContours(line, cs, -1, (255, 230, 0), th, cv2.LINE_AA)
    for x, y in rims(v):
        cv2.line(line, tuple(p[x].round().astype(int).tolist()), tuple(p[y].round().astype(int).tolist()), (255, 230, 0), 2, cv2.LINE_AA)
    eye = p[d['eyes']].mean(0)
    eye_to_chin = abs(np.percentile(p[d['lower_lip'] & d['skin'], 1], 50) - eye[1])
    half = int(2.15 * eye_to_chin)
    c = p[d['skin']]
    c = c[(c[:, 1] < eye[1] + 1.6 * eye_to_chin)]
    mx = (c[:, 0].min() + c[:, 0].max()) / 2
    x0, y0 = int(mx - half), int(eye[1] + 0.25 * eye_to_chin - half)
    for r, im in zip(rows, (ref, grey, line)):
        pad = cv2.copyMakeBorder(im, 900, 900, 900, 900, cv2.BORDER_REPLICATE)
        r.append(
            cv2.copyMakeBorder(
                cv2.resize(pad[y0 + 900 : y0 + 900 + 2 * half, x0 + 900 : x0 + 900 + 2 * half], (W, W), interpolation=cv2.INTER_AREA),
                0,
                0,
                0,
                6,
                cv2.BORDER_CONSTANT,
            )
        )
head = np.zeros((46, (W + 6) * 5, 3), np.uint8)
for j, (_, l) in enumerate(cols):
    cv2.putText(head, l, (j * (W + 6) + 12, 32), 0, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
cv2.imwrite(sys.argv[1], np.vstack([head] + [np.hstack(r) for r in rows]))
