#!/usr/bin/env python3
"""Show the spatial blocks of a track (gsplat_scene.spatial_blocks): sizes, extent, both passes, top-view plot.
  docker/run.sh python3 diag/diag_blocks.py 02      -> outputs/cache/diag/blocks_track02.png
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

track = sys.argv[1] if len(sys.argv) > 1 else '02'
cfg = G.TRACKS[track]
ts, c2w = G.read_result(G.resolve(cfg['poses']))
_, ref = G.read_result(G.resolve(cfg['metric_ref']))
cams = c2w[:, :3, 3] * G.umeyama_scale(c2w[:, :3, 3], ref[:, :3, 3])
fwd = c2w[:, :3, 2]
b = dict(cfg['blocks'], **({'k': int(sys.argv[2])} if len(sys.argv) > 2 else {}))
label, frames = G.spatial_blocks(cams, b['k'], b['margin'], b['seed'])
c = cams - cams.mean(0)
xy = c @ np.linalg.svd(c, full_matrices=False)[2][:2].T
fig, ax = plt.subplots(1, 2, figsize=(16, 7))
ax[0].scatter(xy[:, 0], xy[:, 1], c=label, cmap='tab10', s=4, vmin=0, vmax=9)
for j in range(b['k']):
    core = label == j
    fr = frames[j]
    runs = np.split(fr, np.nonzero(np.diff(fr) > 1)[0] + 1)
    ext = xy[core].max(0) - xy[core].min(0)
    # are both driving directions present in the core? (heading vs the block's mean heading)
    h = fwd[core] @ np.linalg.svd(fwd[core] - 0, full_matrices=False)[2][0]
    info = dict(block=j, core=int(core.sum()), frames=len(fr), runs=[[int(r[0]), int(r[-1])] for r in runs if len(r) > 5],
                extent_m=[round(float(e), 1) for e in ext], held_out=int((fr % 8 == 0).sum()),
                dir_split=[int((h > 0).sum()), int((h <= 0).sum())])
    print(json.dumps(info))
    ax[0].text(*xy[core].mean(0), f'B{j}\n{core.sum()} core\n{len(fr)} frames', ha='center', fontsize=10,
               bbox=dict(fc='w', alpha=0.7))
    ax[1].plot(np.nonzero(core)[0], np.full(core.sum(), j), '|', ms=12, color=plt.cm.tab10(j))
    ax[1].plot(fr, np.full(len(fr), j + 0.3), '|', ms=5, color=plt.cm.tab10(j), alpha=0.5)
ax[0].set_aspect('equal')
ax[0].set_title(f'Track{track}: spatial blocks (k-means of camera centres), LoGeR metres')
ax[1].set_xlabel('frame index')
ax[1].set_ylabel('block (thick = core, thin = training frames incl. margin)')
ax[1].set_title(f'which frames each block trains on (margin {b["margin"]} m)')
fig.tight_layout()
out = ROOT / 'outputs' / 'cache' / 'diag'
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / f'blocks_track{track}_k{b["k"]}.png', dpi=110)
