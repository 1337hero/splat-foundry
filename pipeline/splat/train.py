"""Train the real-time splat from the rendered views. train.py <out_dir> [--steps N] [--cap N]"""

import argparse, json, math, time
from pathlib import Path
import cv2, numpy as np, torch, torch.nn.functional as F
from gsplat import MCMCStrategy, export_splats, rasterization

SH_C0 = 0.28209479177387814
p = argparse.ArgumentParser()
p.add_argument('out', type=Path)
p.add_argument('--steps', type=int, default=15000)
p.add_argument('--cap', type=int, default=700000)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
D = np.load('work/splat/data.npz')
images = torch.from_numpy(D['images'])
view, K = (torch.from_numpy(D[k]).cuda() for k in ('view', 'K'))
held = D['holdout']
train = np.flatnonzero(~held).tolist()
test = np.flatnonzero(held).tolist()
H, W = images.shape[1:3]
images = images.cuda()
get = lambda i: images[i].float() / 255
ax = torch.from_numpy(D['axis']).cuda()
n = len(ax)
quat = F.normalize(
    torch.stack([1 + ax[:, 0], torch.zeros_like(ax[:, 0]), -ax[:, 2], ax[:, 1]], 1) + torch.tensor([1e-6, 0, 0, 0]).cuda(), dim=1
)
size = torch.from_numpy(D['size']).cuda()
P = torch.nn.ParameterDict(
    dict(
        means=torch.from_numpy(D['pts']).cuda(),
        scales=torch.stack([size[:, 0], size[:, 1], size[:, 1]], 1).clamp_min(5e-4).log(),
        quats=quat,
        opacities=torch.full((n,), 0.5).cuda(),
        sh0=((torch.from_numpy(D['color']).cuda() - 0.5) / SH_C0)[:, None],
    )
)
rates = dict(means=1.2e-4, scales=5e-3, quats=1e-3, opacities=4e-2, sh0=4e-3)
opt = {k: torch.optim.Adam([P[k]], lr=r, eps=1e-15) for k, r in rates.items()}
decay = [torch.optim.lr_scheduler.ExponentialLR(opt[k], g ** (1 / a.steps)) for k, g in (('means', 0.02), ('sh0', 0.2), ('scales', 0.2))]
strategy = MCMCStrategy(cap_max=max(a.cap, n), refine_start_iter=300, refine_stop_iter=int(a.steps * 0.75), noise_lr=5e4)
strategy.check_sanity(P, opt)
state = strategy.initialize_state()
draw = lambda i: rasterization(
    P['means'],
    P['quats'],
    P['scales'].exp(),
    P['opacities'].sigmoid(),
    P['sh0'][:, 0] * SH_C0 + 0.5,
    view[i : i + 1],
    K[i : i + 1],
    W,
    H,
    near_plane=0.05,
)
g = torch.exp(-((torch.arange(11).cuda() - 5.0) ** 2) / 4.5)
g = g / g.sum()
across, down = g.view(1, 1, 1, 11).expand(3, 1, 1, 11), g.view(1, 1, 11, 1).expand(3, 1, 11, 1)


def ssim(x, y):
    blur = lambda t: F.conv2d(F.conv2d(t, across, padding=(0, 5), groups=3), down, padding=(5, 0), groups=3)
    x, y = x.permute(2, 0, 1)[None], y.permute(2, 0, 1)[None]
    mx, my = blur(x), blur(y)
    return (
        ((2 * mx * my + 1e-4) * (2 * (blur(x * y) - mx * my) + 9e-4))
        / ((mx**2 + my**2 + 1e-4) * (blur(x * x) - mx**2 + blur(y * y) - my**2 + 9e-4))
    ).mean()


@torch.no_grad()
def check(ids):
    out = []
    for i in ids:
        rgb, al, _ = draw(i)
        t = get(i)
        solid = t[..., 3] > 0.5
        out.append((-10 * math.log10(((rgb[0].clamp(0, 1) - t[..., :3]) ** 2)[solid].mean()), D['face_view'][i]))
    f = lambda w: round(float(np.mean([q for q, k in out if k == w] or [0])), 2)
    return dict(full=f(False), face=f(True))


order, start = [], time.time()
for step in range(a.steps):
    order = order or [train[j] for j in torch.randperm(len(train))]
    i = order.pop()
    t = get(i)
    rgb, al, info = draw(i)
    back = torch.rand(3).cuda()
    x, y = rgb[0] + (1 - al[0]) * back, t[..., :3] + (1 - t[..., 3:]) * back
    loss = (
        0.8 * (x - y).abs().mean()
        + 0.2 * (1 - ssim(x, y))
        + 0.1 * (al[0] - t[..., 3:]).abs().mean()
        + 0.005 * P['opacities'].sigmoid().mean()
        + 0.01 * P['scales'].exp().mean()
    )
    loss.backward()
    for o in opt.values():
        o.step()
        o.zero_grad(set_to_none=True)
    for d in decay:
        d.step()
    strategy.step_post_backward(P, opt, state, step, info, lr=decay[0].get_last_lr()[0])
    if step % 1000 == 999 or step == 199:
        print(
            f'step {step + 1} loss {loss.item():.4f} splats {len(P["means"])} held-out {check(test)} {time.time() - start:.0f}s {torch.cuda.max_memory_allocated() / 1e9:.1f}G',
            flush=True,
        )
with torch.no_grad():
    keep = (P['opacities'].sigmoid() > 0.01) & (P['scales'].exp().amax(1) < 0.3)
    q = {k: v[keep] for k, v in P.items()}
    export_splats(
        q['means'],
        q['scales'],
        F.normalize(q['quats'], dim=1),
        q['opacities'],
        q['sh0'],
        torch.zeros(len(q['means']), 0, 3).cuda(),
        save_to=str(a.out / 'model.ply'),
    )
    tiles = [
        torch.cat([(get(i)[..., :3] + (1 - get(i)[..., 3:]) * 0.57), draw(i)[0][0].clamp(0, 1) + (1 - draw(i)[1][0]) * 0.57], 0)
        for i in test[:3] + test[-3:]
    ]
    cv2.imwrite(str(a.out / 'heldout.jpg'), (torch.cat(tiles, 1).clamp(0, 1).cpu().numpy()[..., ::-1] * 255).astype(np.uint8))
(a.out / 'metrics.json').write_text(
    json.dumps(
        dict(train=check(train[::6]), heldout=check(test), splats=int(keep.sum()), steps=a.steps, seconds=round(time.time() - start)),
        indent=1,
    )
)
print((a.out / 'metrics.json').read_text())
