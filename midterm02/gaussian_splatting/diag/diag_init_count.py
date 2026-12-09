#!/usr/bin/env python3
"""How many init points would gsplat_scene.py start with for a track (CPU only, no training)?
  docker/run.sh python3 diag/diag_init_count.py 02
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]          # midterm02/gaussian_splatting
M2 = ROOT.parent                                    # midterm02 (data)
sys.path.insert(0, str(ROOT / 'scripts'))
import gsplat_scene as G  # noqa: E402

track = sys.argv[1]
cfg, p = G.TRACKS[track], dict(G.PARAMS)
p.update(cfg.get('params', {}))
data = M2 / cfg['data']
ts, c2w = G.read_result(G.resolve(cfg['poses']))
_, ref = G.read_result(G.resolve(cfg['metric_ref']))
s = G.umeyama_scale(c2w[:, :3, 3], ref[:, :3, 3])
c2w[:, :3, 3] *= s
cal, key = G.find_calibration(json.load(open(G.resolve(cfg['calib']))))
K = np.array([[cal['fx'], 0, cal['cx']], [0, cal['fy'], cal['cy']], [0, 0, 1]])
mask = np.ones((928, 1440), bool)
mask[897:] = False   # rough hood band, only for counting
for step, vox in ((8, 0.10), (8, 0.15), (12, 0.15)):
    p.update(init_step=step, init_voxel=vox)
    pts, _, n_raw = G.init_points([data / 'raw_ply' / f'{t}.ply' for t in ts], c2w, K, mask, p)
    print(f'track {track}: scale {s:.4f}, calib {key}, step {step} voxel {vox}: {n_raw} -> {len(pts)} points', flush=True)
