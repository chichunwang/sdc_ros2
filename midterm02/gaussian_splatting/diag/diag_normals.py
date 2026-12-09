#!/usr/bin/env python3
"""Diagnostic (GPU): how much of the scene does the GS7 surface-normal grid cover, for different neighbourhoods?

Two sources of point normals: (a) the fused LoGeR cloud of the training frames (5 cm voxels, >= 3 frames), (b) each
LoGeR frame's own cloud (what GS7 uses). For each (source, k nearest neighbours, planarity threshold, cell size):
planar points, coherent cells, share of road-like cells (normal within 26 deg of up), and the share of a trained
model's Gaussians (opacity weighted) that would get a normal target.

  docker/run.sh python3 diag/diag_normals.py outputs/run/track01_full_2611270009
      -> outputs/cache/diag/normals_<run>.json
"""
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import gsplat_scene as G  # noqa: E402

dev = torch.device('cuda')


def main():
    run = Path(sys.argv[1])
    run = run if run.is_absolute() else ROOT / run
    ti = json.load(open(run / 'test_info.json'))
    ck = torch.load(run / 'ckpt.pt', map_location=dev, weights_only=False)
    track = ck['track']
    p = {**G.PARAMS, **G.TRACKS[track].get('params', {}), **ck['params']}
    cfg = G.TRACKS[track]
    data = G.M2 / cfg['data']
    ts, c2w = G.read_result(G.resolve(cfg['poses']))
    c2w = c2w.copy()
    c2w[:, :3, 3] *= ti['parameters']['pose_scale_to_metres']
    n = len(ts)
    cal, _ = G.find_calibration(json.load(open(G.resolve(cfg['calib']))))
    K = np.array([[cal['fx'], 0, cal['cx']], [0, cal['fy'], cal['cy']], [0, 0, 1]], np.float64)
    cam = json.load(open(data / 'camera_info.json'))
    cam.update(k1=cal['k1'], k2=cal['k2'])
    W, H = int(cam['width']), int(cam['height'])
    maps = cv2.initUndistortRectifyMap(K, np.array([cal['k1'], cal['k2'], 0, 0, 0.0]), None, K, (W, H), cv2.CV_32FC1)
    valid = cv2.remap(np.full((H, W), 255, np.uint8), maps[0], maps[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) == 255
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hood, _ = G.hood_mask(G.load_images([data / 'images' / f'{ts[i]}.jpg' for i in np.linspace(0, n - 1, 200).astype(int)], maps), valid, p)
    mask = valid & ~hood
    z = np.load(sorted((ROOT / 'outputs' / 'cache' / 'sky').glob(f'track{track}_*.npz'))[0])
    fb, bits = H * W // 8, z['bits']
    train_ids = np.nonzero(np.arange(n) % p['test_every'])[0]
    plys = [data / 'raw_ply' / f'{t}.ply' for t in ts]
    xyz, _, n_raw, n_vox = G.fused_cloud(plys, train_ids[::p['normal_step']], c2w, K, cam, mask, p,
                                         lambda i: np.unpackbits(bits[i * fb:(i + 1) * fb]).reshape(H, W).astype(bool),
                                         0.05, 3)
    up = -c2w[:, :3, 1].mean(0)
    up = torch.tensor(up / np.linalg.norm(up), dtype=torch.float32, device=dev)
    means = ck['splats']['means']
    opa = torch.sigmoid(ck['splats']['opacities'])
    rows = []
    sky_of = lambda i: np.unpackbits(bits[i * fb:(i + 1) * fb]).reshape(H, W).astype(bool)   # noqa: E731

    def evaluate(P, N_, cell, extra):
        keys, nrm, org, st = G.normal_grid(P, N_, dict(p, normal_cell=cell), dev)
        kq = G.pack_cells(torch.floor(means / cell).long(), org)
        pos = torch.searchsorted(keys, kq).clamp(max=len(keys) - 1)
        hit = (keys[pos] == kq) & (kq >= 0)
        st.update(extra, cell=cell, planar_points=len(P), road_like_cells=float(((nrm @ up).abs() > 0.9).float().mean()),
                  gauss_target_frac_by_opacity=float((opa * hit).sum() / opa.sum()))
        rows.append(st)
        print(json.dumps(st), flush=True)

    for knn, plan in itertools.product((16, 32), (0.25, 0.5)):
        X, nrm, pl = G.point_normals(xyz, knn, dev)                       # fused cloud (thick where frames disagree)
        for cell in (0.15, 0.3):
            evaluate(X[pl < plan], nrm[pl < plan], cell, dict(source='fused', knn=knn, planarity=plan))
        q = dict(p, normal_knn=knn, normal_planarity=plan)
        P, N_, fst = G.frame_normals(plys, train_ids[::p['normal_step']], c2w, K, cam, mask, q, sky_of, dev)
        for cell in (0.15, 0.3):
            evaluate(P, N_, cell, dict(source='frames', knn=knn, planarity=plan, frame_points=fst['points']))
    out = ROOT / 'outputs' / 'cache' / 'diag' / f'normals_{run.name}.json'
    json.dump(dict(run=run.name, cloud_points=len(xyz), raw_points=n_raw, voxels=n_vox, rows=rows), open(out, 'w'), indent=1)
    print('->', out)


if __name__ == '__main__':
    main()
