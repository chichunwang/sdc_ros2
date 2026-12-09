#!/usr/bin/env python3
"""Diagnostic: LoGeR depth by image region (is the sky far away in LoGeR?) and how many points per frame.
  docker/run.sh python3 diag/diag_loger_depth.py 01
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import gsplat_scene as G  # noqa: E402

track = sys.argv[1] if len(sys.argv) > 1 else '01'
cfg = G.TRACKS[track]
data = G.M2 / cfg['data']
cam = json.load(open(data / 'camera_info.json'))
ts, _ = G.read_result(G.resolve(cfg['poses']))
Ko = np.array([[cam['fx'], 0, cam['cx']], [0, cam['fy'], cam['cy']], [0, 0, 1]])
for i in np.linspace(0, len(ts) - 1, 5).astype(int):
    xyz, rgb = G.read_ply_xyzrgb(data / 'raw_ply' / f'{ts[i]}.ply')
    z = xyz[:, 2]
    u = Ko[0, 0] * xyz[:, 0] / z + Ko[0, 2]
    v = Ko[1, 1] * xyz[:, 1] / z + Ko[1, 2]
    hsv = cv2.cvtColor(rgb[None].astype(np.uint8), cv2.COLOR_RGB2HSV)[0].astype(float)
    skyish = (hsv[:, 2] > 190) & (hsv[:, 1] < 40) & (v < 400)
    print(f'frame {i}: n={len(z)}, z percentiles all {np.percentile(z, [1, 50, 90, 99, 99.9]).round(1)}, '
          f'u range {u.min():.0f}..{u.max():.0f}, v range {v.min():.0f}..{v.max():.0f}')
    print(f'   sky-coloured top points: {skyish.sum()} z median {np.median(z[skyish]) if skyish.any() else 0:.1f} '
          f'p10 {np.percentile(z[skyish], 10) if skyish.any() else 0:.1f}; non-sky top (v<400) z median '
          f'{np.median(z[(v < 400) & ~skyish]):.1f}', flush=True)
