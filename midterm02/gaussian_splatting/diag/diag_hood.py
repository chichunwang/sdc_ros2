#!/usr/bin/env python3
"""Diagnostic: where is the ego hood? temporal std and persistent vertical edges in the bottom rows.
  docker/run.sh python3 diag/diag_hood.py 01
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]          # midterm02/gaussian_splatting
M2 = ROOT.parent                                    # midterm02 (data)
track = sys.argv[1] if len(sys.argv) > 1 else '01'
data = M2 / ('data/data_VSLAM-T1/Track1/data' if track == '01' else 'data/data_VSLAM-T2/Track2/data')
files = sorted((data / 'images').glob('*.jpg'))
sel = [files[i] for i in np.linspace(0, len(files) - 1, 200).astype(int)]
g = np.stack([cv2.imread(str(f), cv2.IMREAD_GRAYSCALE).astype(np.float32) for f in sel])
std = g.std(0)
mean = g.mean(0)
gy = np.abs(np.diff(g, axis=1)).mean(0)          # mean |d/dy|, persistent edges survive the average
h, w = std.shape
print('std percentiles bottom 40 rows:', np.percentile(std[-40:], [5, 25, 50, 75, 95]).round(1))
print('std percentiles rows 600-800:', np.percentile(std[600:800], [5, 50, 95]).round(1))
for x in (100, 400, 720, 1000, 1350):
    col = std[-80:, x]
    print(f'col {x}: std rows -80..-1 every 8:', col[::8].round(1), ' |dy| max row', h - 80 + int(np.argmax(gy[-80:, x])), round(float(gy[-80:, x].max()), 1))
out = ROOT / 'outputs/cache/diag'
out.mkdir(parents=True, exist_ok=True)
vis = np.concatenate([np.clip(std * 4, 0, 255), np.clip(gy * 8, 0, 255), mean], 0).astype(np.uint8)
cv2.imwrite(str(out / f'hood_t{track}.png'), vis[:, ::2])
