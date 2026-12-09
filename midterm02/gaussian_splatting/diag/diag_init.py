#!/usr/bin/env python3
"""Diagnostic: do LoGeR points of frame j, moved with our poses, land on the right pixels of frame i?
Renders opaque small splats of one source frame into a target view and reports PSNR on covered pixels.
  docker/run.sh python3 diag/diag_init.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]          # midterm02/gaussian_splatting
M2 = ROOT.parent                                    # midterm02 (data)
sys.path.insert(0, str(ROOT / 'scripts'))
import gsplat_scene as G  # noqa: E402
from gsplat import rasterization  # noqa: E402

cfg = G.TRACKS['01']
data = M2 / cfg['data']
ts, c2w = G.read_result(G.resolve(cfg['poses']))
_, ref = G.read_result(G.resolve(cfg['metric_ref']))
s = G.umeyama_scale(c2w[:, :3, 3], ref[:, :3, 3])
c2w[:, :3, 3] *= s
cal, _ = G.find_calibration(json.load(open(G.resolve(cfg['calib']))))
K = np.array([[cal['fx'], 0, cal['cx']], [0, cal['fy'], cal['cy']], [0, 0, 1]])
w, h = 1440, 928
maps = cv2.initUndistortRectifyMap(K, np.array([cal['k1'], cal['k2'], 0, 0, 0.]), None, K, (w, h), cv2.CV_32FC1)
dev = 'cuda'
out = ROOT / 'outputs/cache/diag'
out.mkdir(parents=True, exist_ok=True)
Kt = torch.tensor(K, dtype=torch.float32, device=dev)


def rend(pts, cols, i):
    n = len(pts)
    m = torch.tensor(pts, dtype=torch.float32, device=dev)
    img, alpha, _ = rasterization(m, torch.tensor([[1., 0, 0, 0]], device=dev).repeat(n, 1),
                                  torch.full((n, 3), 0.02, device=dev), torch.ones(n, device=dev),
                                  torch.tensor(cols, dtype=torch.float32, device=dev) / 255,
                                  torch.linalg.inv(torch.tensor(c2w[i], dtype=torch.float32, device=dev))[None], Kt[None], w, h)
    return img[0].cpu().numpy(), alpha[0, ..., 0].cpu().numpy()


res = {}
i = 520
gt = cv2.cvtColor(cv2.remap(cv2.imread(str(data / 'images' / f'{ts[i]}.jpg')), maps[0], maps[1], cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB) / 255.
tiles = [gt]
print('step length around i [m]:', np.linalg.norm(c2w[i + 1, :3, 3] - c2w[i, :3, 3]))
for j in (i, i - 10, i + 10, i - 30, i + 30):
    xyz, rgb = G.read_ply_xyzrgb(data / 'raw_ply' / f'{ts[j]}.ply')
    ok = (xyz[:, 2] > 1) & (xyz[:, 2] < 60)
    pw = xyz[ok] @ c2w[j, :3, :3].T + c2w[j, :3, 3]
    img, a = rend(pw, rgb[ok], i)
    cov = a > 0.5
    psnr = -10 * np.log10(((img - gt) ** 2)[cov].mean())
    res[j] = dict(psnr_covered=float(psnr), coverage=float(cov.mean()), n=int(ok.sum()),
                  dist_m=float(np.linalg.norm(c2w[j, :3, 3] - c2w[i, :3, 3])))
    tiles.append(img)
    print(j, res[j], flush=True)
grid = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:6], 1)], 0)
cv2.imwrite(str(out / 'reproj_520.jpg'), cv2.cvtColor((grid.clip(0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)[::2, ::2])
json.dump(res, open(out / 'reproj_520.json', 'w'), indent=1)
