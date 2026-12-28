"""Print the candidate lights as azimuth_elevation_size, split into batches. light_grid.py <batches>"""

import sys
from itertools import product

everywhere = product((-90, -67, -45, -22, 0, 22, 45, 67, 90), (-30, -10, 5, 20, 35, 50, 65, 80), (0.3, 1.2))
in_front = product((-60, -45, -30, -15, 0, 15, 30), (0, 15, 30, 45, 60), (0.3, 0.7, 1.2, 2.5))
lights = ['amb', *dict.fromkeys(f'{az}_{el}_{size}' for az, el, size in (*everywhere, *in_front))]
batches = int(sys.argv[1])
for k in range(batches):
    print(','.join(lights[k::batches]))
