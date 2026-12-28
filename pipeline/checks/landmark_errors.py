import sys, numpy as np, cv2

d = np.load(sys.argv[1])
tiles = []
for i, n in enumerate(d['names']):
    a = cv2.imread(f'work/fitset/{n}.png')
    w = d['weights'][i]
    for p, q, k in zip(d['points'][i], d['fitted'][i], w):
        if k <= 0:
            continue
        p, q = [tuple(int(v) for v in x) for x in (p, q)]
        cv2.line(a, p, q, (0, 255, 255), 2)
        cv2.circle(a, p, 3, (0, 255, 0), -1)
        cv2.circle(a, q, 2, (60, 60, 255), -1)
    tiles.append(cv2.resize(a[150:1300, 150:1300] if i else a[100:900, 250:1050], (900, 900)))
cv2.imwrite(sys.argv[2], np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
