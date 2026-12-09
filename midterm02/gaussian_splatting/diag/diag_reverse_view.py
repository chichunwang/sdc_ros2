#!/usr/bin/env python3
"""Diagnostic (GPU): does the scene blur when looked at against the driving direction because no training camera
ever looked that way?

1. Angular coverage per Gaussian: for every `--step`-th training frame, every Gaussian centre inside the frustum
   (0.5-60 m) records the horizontal direction from which it was seen, in 8 azimuth bins (45 deg each, around the
   mean route up). Reported opacity-weighted over the Gaussians seen at least once: number of bins, and the share
   seen from two opposite bins (front and back). Frustum test only (no occlusion), so this is an upper bound.
2. Per place (the diag_topdown.py places, plus places where Track2 drives back the other way): the real image, the
   render from the same pose, the render turned 180 deg (same place, looking back), and when a camera of the other
   driving direction is within 6 m: its real image vs the render from its pose (held-out frames preferred; marked).
   `reverse_cams_30m` = training cameras within 30 m that look the other way (heading dot < -0.5).

  docker/run.sh python3 diag/diag_reverse_view.py outputs/run/<run>
      -> outputs/cache/diag/reverse_<run>/{place_*.jpg, stats.json}
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'diag'))
import gsplat_scene as G  # noqa: E402
from diag_topdown import rend, to8, label, dev  # noqa: E402

BINS = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--step', type=int, default=4, help='training frames: every step-th')
    a = ap.parse_args()
    t_all = time.time()
    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    out = ROOT / 'outputs' / 'cache' / 'diag' / f'reverse_{run.name}'
    out.mkdir(parents=True, exist_ok=True)
    ti = json.load(open(run / 'test_info.json'))
    ck = torch.load(run / 'ckpt.pt', map_location=dev, weights_only=False)
    track = ck['track']
    p = {**G.PARAMS, **G.TRACKS[track].get('params', {}), **ck['params']}
    sp = {k: v.detach() for k, v in ck['splats'].items()}
    sh, bg, aa = p['sh_degree'], ck['bg'], p.get('antialiased', False)
    prm = ti['parameters']
    data = G.M2 / prm['track']['data']
    ts, c2w = G.read_result(G.resolve(prm['track']['poses']))
    c2w = c2w.copy()
    c2w[:, :3, 3] *= prm['pose_scale_to_metres']
    n = len(ts)
    cal = prm['calibration']
    K = np.array([[cal['fx'], 0, cal['cx']], [0, cal['fy'], cal['cy']], [0, 0, 1]], np.float64)
    cam = json.load(open(data / 'camera_info.json'))
    W, H = int(cam['width']), int(cam['height'])
    C = c2w[:, :3, 3]
    test = np.arange(n) % p['test_every'] == 0
    train_ids = np.nonzero(~test)[0]
    N = len(sp['means'])
    maps = cv2.initUndistortRectifyMap(K, np.array([cal['k1'], cal['k2'], 0, 0, 0.0]), None, K, (W, H), cv2.CV_32FC1)
    ups, fwds, rights = G.route_frames(c2w)
    up = ups.mean(0)
    up /= np.linalg.norm(up)
    ex = np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0])
    ex /= np.linalg.norm(ex)
    ey = np.cross(up, ex)
    print(f'{run.name}: track {track}, {N:,} Gaussians, {n} frames', flush=True)

    # 1. angular coverage
    t0 = time.time()
    means = sp['means']
    bits = torch.zeros(N, dtype=torch.uint8, device=dev)
    exy = torch.tensor(np.stack([ex, ey]), dtype=torch.float32, device=dev)
    fx, fy, cx_, cy_ = (float(v) for v in (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    for i in train_ids[::a.step]:
        w2c = torch.linalg.inv(torch.tensor(c2w[i], dtype=torch.float32, device=dev))
        pc = means @ w2c[:3, :3].T + w2c[:3, 3]
        zg = pc[:, 2]
        u = fx * pc[:, 0] / zg + cx_
        v = fy * pc[:, 1] / zg + cy_
        ok = (zg > 0.5) & (zg < 60) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx = torch.nonzero(ok)[:, 0]
        d = torch.tensor(C[i], dtype=torch.float32, device=dev) - means[idx]     # Gaussian -> camera
        h = d @ exy.T
        b = ((torch.atan2(h[:, 1], h[:, 0]) + math.pi) / (2 * math.pi / BINS)).long().clamp(0, BINS - 1)
        bits[idx] |= (1 << b).to(torch.uint8)
    t_cov = time.time() - t0
    seen = bits > 0
    nb = sum(((bits >> k) & 1) for k in range(BINS)).float()
    rot = ((bits >> (BINS // 2)) | (bits << (BINS // 2))).to(torch.uint8)
    opposite = (bits & rot) > 0
    wts = torch.sigmoid(sp['opacities'])[seen]
    wfrac = lambda m: float((wts * m[seen].float()).sum() / wts.sum())   # noqa: E731
    cov = dict(frames=len(train_ids[::a.step]), seen_frac=float(seen.float().mean()),
               bins_hist_w={str(k): wfrac(nb == k) for k in range(1, BINS + 1)},
               bins_median_w=float(nb[seen][torch.argsort(nb[seen])][int(seen.sum()) // 2]),
               seen_from_opposite_sides_w=wfrac(opposite),
               seen_from_at_most_90deg_w=wfrac(nb <= 2), seconds=t_cov)
    print('coverage:', json.dumps(cov), flush=True)
    del bits, nb, rot, opposite

    # 2. places: forward / turned 180 deg / other driving direction
    head = fwds / np.linalg.norm(fwds, axis=1, keepdims=True)
    locs = [n // 4]
    for _ in range(2):
        dmin = np.min(np.linalg.norm(C[:, None, :] - C[locs][None], axis=2), axis=1)
        locs.append(int(np.argmax(dmin)))
    # add places that have an opposite-direction camera within 6 m (Track2: out-and-back streets)
    cand = []
    for i in np.linspace(0, n - 1, 60).astype(int):
        dd = np.linalg.norm(C - C[i], axis=1)
        opp = np.nonzero((dd < 6.0) & (head @ head[i] < -0.8))[0]
        if len(opp):
            cand.append(int(i))
    for i in cand[::max(1, len(cand) // 3)][:3]:
        locs.append(i)
    s2 = 0.4
    w2, h2 = int(W * s2) // 2 * 2, int(H * s2) // 2 * 2
    K2 = torch.tensor(K, dtype=torch.float32, device=dev)
    K2[:2] *= s2
    places = []
    blank = np.zeros((h2, w2, 3), np.uint8)
    for li, i in enumerate(locs):
        dd = np.linalg.norm(C - C[i], axis=1)
        rev30 = int(((dd < 30) & (head @ head[i] < -0.5) & ~test).sum())
        fwd30 = int(((dd < 30) & (head @ head[i] > 0.5) & ~test).sum())
        R = np.eye(4)
        R[:3, :3] = cv2.Rodrigues(up * math.pi)[0]
        m_rev = c2w[i].copy()
        m_rev[:3, :3] = R[:3, :3] @ c2w[i][:3, :3]
        nbr = [j for j in (i - 1, i + 1) if 0 <= j < n and not test[j]] or [i]
        e = ck['expo'][nbr].mean(0)

        def show(m, ex_, shd=sh):
            with torch.no_grad():
                img, _, _ = rend(sp, m, K2, w2, h2, shd, bg, aa)
            return G.apply_expo(img[..., :3], ex_).clamp(0, 1)

        real = cv2.resize(G.load_images([data / 'images' / f'{ts[i]}.jpg'], maps)[0], (w2, h2), interpolation=cv2.INTER_AREA)
        row = [label(real, f'real frame {i}{" (held-out)" if test[i] else ""}'),
               label(to8(show(c2w[i], e)), 'render, same pose'),
               label(to8(show(m_rev, e)), 'render turned 180 deg'),
               label(to8(show(m_rev, e, 0)), 'turned 180 deg, SH degree 0 (no view dependence)')]
        pl = dict(frame=int(i), held_out=bool(test[i]), train_cams_30m_same_dir=fwd30, train_cams_30m_reverse=rev30)
        opp = np.nonzero((dd < 6.0) & (head @ head[i] < -0.8))[0]
        if len(opp):
            ho = opp[test[opp]]
            j = int(ho[np.argmin(dd[ho])]) if len(ho) else int(opp[np.argmin(dd[opp])])
            nbj = [k for k in (j - 1, j + 1) if 0 <= k < n and not test[k]] or [j]
            img = show(c2w[j], ck['expo'][nbj].mean(0))
            gt = torch.from_numpy(G.load_images([data / 'images' / f'{ts[j]}.jpg'], maps)[0]).to(dev).float() / 255
            gt2 = torch.nn.functional.interpolate(gt.permute(2, 0, 1)[None], (h2, w2), mode='area')[0].permute(1, 2, 0)
            ps = float(-10 * torch.log10(((img - gt2) ** 2).mean()))
            row = row[:3] + [label(to8(gt2), f'real frame {j} other direction{" (held-out)" if test[j] else " (TRAINING)"}'),
                             label(to8(img), f'render at frame {j}: {ps:.1f} dB')]
            pl.update(other_direction_frame=j, other_direction_held_out=bool(test[j]),
                      other_direction_dist_m=float(dd[j]), other_direction_psnr=ps)
        else:
            row += [label(blank, 'never driven the other way here')]
        cv2.imwrite(str(out / f'place_{li}_frame{i:05d}.jpg'), np.concatenate(row, 1)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        places.append(pl)
        print('place:', json.dumps(pl), flush=True)
    stats = dict(run=run.name, track=track, coverage=cov, places=places, seconds=time.time() - t_all)
    json.dump(stats, open(out / 'stats.json', 'w'), indent=1)
    print('->', out, flush=True)


if __name__ == '__main__':
    main()
