"""Photograph the reference splat from the front, 35 and 90 degrees, and crop each view to the target's size. -> work/fitset/, work/fitset_cams.json"""

import json, subprocess, cv2, numpy as np

SIZE, SHOT, ORBIT, VIEW_HEIGHT = 1408, 2816, 7.4599, 2.08
VIEWS = (('b_front', 0, 0.5), ('c_q35', 35, 0.47), ('d_profile', 90, 0.47))

cv2.imwrite('work/fitset/a_s11.png', cv2.imread('refs/target.png')[:, :, :3])
cameras = {}
for name, yaw, centre in VIEWS:
    shot = f'work/views/big{yaw}.png'
    viewer = ['viewer/target/release/splat-viewer', 'refs/reference_splat.ply', '--screenshot', shot]
    subprocess.run([*viewer, '--yaw', str(yaw), '--pitch', '0', '--size', str(SHOT)], check=True, capture_output=True)
    image = cv2.imread(shot)[:, :, :3]
    x0, y0 = int(centre * SHOT) - SIZE // 2, int(0.21 * SHOT) - SIZE // 2
    top = max(0, -y0)
    crop = np.full((SIZE, SIZE, 3), image[0, 0])
    crop[top:] = image[y0 + top : y0 + SIZE, x0 : x0 + SIZE]
    cv2.imwrite(f'work/fitset/{name}.png', crop)
    cameras[name] = [SHOT * ORBIT / VIEW_HEIGHT, SHOT / 2 - x0, SHOT / 2 - y0]
json.dump(cameras, open('work/fitset_cams.json', 'w'), indent=1)
