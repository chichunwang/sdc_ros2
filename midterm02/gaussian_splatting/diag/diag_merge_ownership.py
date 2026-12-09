#!/usr/bin/env python3
"""Dry run of gsplat_merge.py's ownership rule on some segment runs (CPU, writes nothing).

  docker/run.sh python3 diag/diag_merge_ownership.py outputs/run/<seg> ...
For each segment: how many of its Gaussians have their nearest camera inside its core, and where the dropped ones are
(nearest camera in an earlier / later core).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import gsplat_scene as G  # noqa: E402

runs = [Path(r) if Path(r).is_absolute() else ROOT / r for r in sys.argv[1:]]
infos = [json.load(open(r / 'test_info.json')) for r in runs]
prm = infos[0]['parameters']
segs_all = G.TRACKS[infos[0]['track']]['segments']
ts, c2w = G.read_result(G.resolve(prm['track']['poses']))
n_all = len(ts)
bounds = [0] + [(b0 + a1) // 2 for (_, a1), (b0, _) in zip(segs_all[:-1], segs_all[1:])] + [n_all]
tree = cKDTree(c2w[:, :3, 3] * prm['pose_scale_to_metres'])
for r, i in zip(runs, infos):
    k = i['parameters']['params']['segment_index']
    c0, c1 = bounds[k], bounds[k + 1]
    m = torch.load(r / 'ckpt.pt', map_location='cpu', weights_only=False)['splats']['means'].numpy().astype(np.float64)
    d, near = tree.query(m, workers=-1)
    keep = (near >= c0) & (near < c1)
    s0, s1 = segs_all[k]
    print(json.dumps(dict(run=r.name, seg=k, frames=[s0, s1], core=[c0, c1], n=len(m), kept=float(keep.mean()),
                          dropped_to_earlier=float((near < c0).mean()), dropped_to_later=float((near >= c1).mean()),
                          dropped_outside_segment=float(((near < s0) | (near >= s1)).mean()),
                          dist_to_cam_median_kept=float(np.median(d[keep])))), flush=True)
