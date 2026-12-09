#!/usr/bin/env python3
"""Diagnostic (CPU): size / opacity / distance-to-route statistics of a Track1 and a diverged Track2 checkpoint.
  docker/run.sh python3 diag/diag_ckpt_stats.py
"""
import sys, json, numpy as np, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "scripts"))
import gsplat_scene as G
from scipy.spatial import cKDTree
for run, track in (('outputs/run/track01_full_2611270009', '01'), ('outputs/run/track02_test_2611270129', '02')):
    ck = torch.load(run + '/ckpt.pt', map_location='cpu', weights_only=False)
    sp = ck['splats']
    s = torch.exp(sp['scales']).max(-1).values.numpy()
    o = torch.sigmoid(sp['opacities']).numpy()
    m = sp['means'].numpy()
    cfg = G.TRACKS[track]
    ts, c2w = G.read_result(G.resolve(cfg['poses'])); _, ref = G.read_result(G.resolve(cfg['metric_ref']))
    c = c2w[:, :3, 3] * G.umeyama_scale(c2w[:, :3, 3], ref[:, :3, 3])
    d, _ = cKDTree(c).query(m)
    big = s > 1.0
    print(run, 'step', ck.get('step'), 'n', len(o), 'opa mean %.3f' % o.mean(), 'opa<0.01 %.3f' % (o < 0.01).mean(),
          'scale pct50/90/99/99.9', np.percentile(s, [50, 90, 99, 99.9]).round(3),
          'big(>1m) frac %.4f' % big.mean(), 'dist-to-route of big pct10/50/90', np.percentile(d[big], [10, 50, 90]).round(1) if big.any() else None,
          'all dist pct50/90', np.percentile(d, [50, 90]).round(1), 'big opa mean %.3f' % (o[big].mean() if big.any() else 0), flush=True)
