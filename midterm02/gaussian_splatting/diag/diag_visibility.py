#!/usr/bin/env python3
"""Diagnostic (CPU only): in what fraction of the training images is a scene point inside the camera frustum?

Adam divides each parameter's step by the root of its running mean squared gradient (memory ~1000 steps). A Gaussian
that is drawn in a fraction f of the randomly ordered training steps gets v ~ f * g^2, so one visit moves it by about
lr / sqrt(f) in total (the momentum tail sums to g / sqrt(v)). This script measures f for Track1 (3 laps of a small
loop) and Track2 (one long route) from LoGeR points, with the same frustum test gsplat uses for radii > 0
(in front of the camera, projected inside the image), and also with a 60 m far limit.

  docker/run.sh python3 diag/diag_visibility.py          # writes outputs/cache/diag/visibility.{png,json}
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import gsplat_scene as G  # noqa: E402

FRAME_STEP, VOXEL, N_PTS = 40, 0.5, 100_000


def track_fractions(track):
    cfg = G.TRACKS[track]
    data = G.M2 / cfg['data']
    p = dict(G.PARAMS, **cfg.get('params', {}), loger_undistort=True)
    ts, c2w = G.read_result(G.resolve(cfg['poses']))
    _, c2w_ref = G.read_result(G.resolve(cfg['metric_ref']))
    c2w = c2w.copy()
    c2w[:, :3, 3] *= G.umeyama_scale(c2w[:, :3, 3], c2w_ref[:, :3, 3])
    cal, _ = G.find_calibration(json.load(open(G.resolve(cfg['calib']))))
    K = np.array([[cal['fx'], 0, cal['cx']], [0, cal['fy'], cal['cy']], [0, 0, 1]], np.float64)
    cam = json.load(open(data / 'camera_info.json'))
    cam.update(k1=cal['k1'], k2=cal['k2'])
    w, h = int(cam['width']), int(cam['height'])
    mask = np.ones((h, w), bool)
    pts = []
    for i in range(0, len(ts), FRAME_STEP):
        _, _, _, xyz, _ = G.loger_frame(data / 'raw_ply' / f'{ts[i]}.ply', K, cam, p, mask)
        pts.append(xyz @ c2w[i, :3, :3].T + c2w[i, :3, 3])
    pts = np.concatenate(pts)
    _, first = np.unique(np.floor(pts / VOXEL).astype(np.int64), axis=0, return_index=True)
    pts = pts[first]
    pts = pts[np.random.default_rng(0).permutation(len(pts))[:N_PTS]]
    train = np.array([i for i in range(len(ts)) if i % p['test_every']])
    hits, hits60 = np.zeros(len(pts)), np.zeros(len(pts))
    for i in train:
        R, t = c2w[i, :3, :3], c2w[i, :3, 3]
        pc = (pts - t) @ R                       # world -> camera (OpenCV)
        z = pc[:, 2]
        u = K[0, 0] * pc[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
        v = K[1, 1] * pc[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
        inside = (z > 0.01) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        hits += inside
        hits60 += inside & (z < 60)
    f, f60 = hits / len(train), hits60 / len(train)
    seen = f60 > 0
    res = dict(track=track, n_points=int(len(pts)), n_train=int(len(train)),
               f_median=float(np.median(f[f > 0])), f60_median=float(np.median(f60[seen])),
               f60_p10=float(np.percentile(f60[seen], 10)), f60_p90=float(np.percentile(f60[seen], 90)),
               adam_step_amplification_median=float(1 / np.sqrt(np.median(f60[seen]))))
    return res, f60[seen]


def main():
    out = ROOT / 'outputs' / 'cache' / 'diag'
    out.mkdir(parents=True, exist_ok=True)
    res, fr = [], {}
    for t in ('01', '02'):
        r, f60 = track_fractions(t)
        res.append(r)
        fr[t] = f60
        print(json.dumps(r), flush=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.logspace(-4, 0, 60)
    for t, c in (('01', 'tab:blue'), ('02', 'tab:red')):
        ax.hist(fr[t], bins=bins, histtype='step', lw=1.6, color=c, density=True,
                label=f'Track{t}: median f = {np.median(fr[t]):.3f} (Adam step x{1 / np.sqrt(np.median(fr[t])):.1f})')
    ax.set_xscale('log')
    ax.set_xlabel('fraction of training images in which a LoGeR point is in the frustum (z < 60 m)')
    ax.set_ylabel('density')
    ax.set_title('How often a scene point is seen: one long route vs three laps of a loop')
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / 'visibility.png', dpi=120)
    json.dump(res, open(out / 'visibility.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
