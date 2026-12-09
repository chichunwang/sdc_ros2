#!/usr/bin/env python3
"""Diagnostic (CPU): where are the largest Gaussians of a checkpoint, and from how far are they seen?

For the top 1 % by largest axis and for a random sample of all Gaussians: distance to the nearest camera centre,
height above the camera path (world "up" from the mean camera -y axis), opacity, and over the training cameras in
whose frustum the Gaussian falls: that fraction, the median viewing distance and its projected size in pixels.

  docker/run.sh python3 diag/diag_big_gaussians.py outputs/run/<run> [more runs...]
  -> prints one JSON line per run and writes outputs/cache/diag/big_gaussians_<run>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import gsplat_scene as G  # noqa: E402

N_SAMPLE = 5000


def views(m, s, c2w, K, w, h, train):
    """Per point: fraction of training frames with the point in the frustum, median distance, median size [px]."""
    Z = np.full((len(train), len(m)), np.nan, np.float32)
    for t, i in enumerate(train):
        pc = (m - c2w[i, :3, 3]) @ c2w[i, :3, :3]
        z = pc[:, 2]
        u = K[0, 0] * pc[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
        v = K[1, 1] * pc[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
        ok = (z > 0.01) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        Z[t, ok] = z[ok]
    seen = ~np.isnan(Z)
    md = np.full(len(m), np.nan)
    any_ = seen.any(0)
    md[any_] = np.nanmedian(Z[:, any_], 0)
    return seen.mean(0), md, K[0, 0] * s / md


def main():
    out_dir = ROOT / 'outputs' / 'cache' / 'diag'
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in sys.argv[1:]:
        run = Path(r) if Path(r).is_absolute() else ROOT / r
        info = json.load(open(run / 'test_info.json'))
        prm = info['parameters']
        ck = torch.load(run / 'ckpt.pt', map_location='cpu', weights_only=False)
        sp = ck['splats']
        s = torch.exp(sp['scales']).max(-1).values.numpy()
        o = torch.sigmoid(sp['opacities']).numpy()
        m = sp['means'].numpy().astype(np.float64)
        ts, c2w = G.read_result(G.resolve(prm['track']['poses']))
        c2w = c2w.copy()
        c2w[:, :3, 3] *= prm['pose_scale_to_metres']
        cal = prm['calibration']
        K = np.array([[cal['fx'], 0, cal['cx']], [0, cal['fy'], cal['cy']], [0, 0, 1]], np.float64)
        w, h = prm['image_size']
        train = np.array([i for i in range(len(ts)) if i % prm['params']['test_every']])[::2]
        up = -c2w[:, :3, 1].mean(0)
        up /= np.linalg.norm(up)
        rng = np.random.default_rng(0)
        big = np.argsort(s)[-max(1, len(s) // 100):]
        groups = {'top1pct_size': rng.choice(big, min(N_SAMPLE, len(big)), replace=False),
                  'random': rng.choice(len(s), N_SAMPLE, replace=False)}
        cams = c2w[:, :3, 3]
        res = dict(run=run.name, experiment=info.get('experiment'), n=int(len(s)), size_p99=float(np.percentile(s, 99)),
                   size_top1pct_min=float(s[big].min()))
        for g, idx in groups.items():
            d_route = np.sqrt(((m[idx, None, :] - cams[None, ::4]) ** 2).sum(-1)).min(1)
            k = np.sqrt(((m[idx, None, :] - cams[None, ::4]) ** 2).sum(-1)).argmin(1)
            height = ((m[idx] - cams[::4][k]) * up).sum(-1)
            f, md, px = views(m[idx], s[idx], c2w, K, w, h, train)
            seen = f > 0
            res[g] = dict(size_median=float(np.median(s[idx])), opacity_median=float(np.median(o[idx])),
                          route_dist_median=float(np.median(d_route)), route_dist_p90=float(np.percentile(d_route, 90)),
                          height_median=float(np.median(height)), height_p90=float(np.percentile(height, 90)),
                          frac_in_frustum_median=float(np.median(f)), never_in_frustum=float(1 - seen.mean()),
                          view_dist_median=float(np.nanmedian(md)), view_dist_p90=float(np.nanpercentile(md, 90)),
                          size_px_median=float(np.nanmedian(px)))
        print(json.dumps(res), flush=True)
        json.dump(res, open(out_dir / f'big_gaussians_{run.name}.json', 'w'), indent=2)
        del ck, sp


if __name__ == '__main__':
    main()
