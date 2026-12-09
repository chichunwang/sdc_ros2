#!/usr/bin/env python3
"""Diagnostic (GPU): how far from the road can the scene be cut (scripts/gsplat_route_crop.py) before the driver view
suffers, and how does it look?

Per Gaussian: horizontal distance to the route and height above the road (route_geometry of gsplat_route_crop.py).
Reports opacity-weighted histograms, and per crop radius (height band fixed): Gaussians dropped and driver-view PSNR
on 40 held-out frames (non-sky pixels; far buildings and trees beyond the radius become background there).
Renders per diag_topdown.py place: an oblique "viewer" view (30 m back, 25 m up), a bird's-eye view 60 m up, plus
one overview of the whole route.

  docker/run.sh python3 diag/diag_route_crop.py outputs/run/<run>
      -> outputs/cache/diag/route_crop_<run>/{place_*.jpg, overview.jpg, stats.json, stats.png}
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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'diag'))
import gsplat_scene as G  # noqa: E402
from gsplat_route_crop import route_geometry, camera_height  # noqa: E402
from diag_topdown import look, rend, subset, to8, label, dev  # noqa: E402

RADII = (15.0, 25.0, 40.0, 60.0)
ABOVE, BELOW = 20.0, 3.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--radii', type=float, nargs='+', default=list(RADII))
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    t_all = time.time()
    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    out = ROOT / 'outputs' / 'cache' / 'diag' / f'route_crop_{run.name}{a.tag}'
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
    N = len(sp['means'])
    hcam = camera_height(ti, run)
    print(f'{run.name}: track {track}, {N:,} Gaussians, camera {hcam:.2f} m', flush=True)

    horiz, height = route_geometry(sp['means'], c2w, hcam)
    opa = torch.sigmoid(sp['opacities'])
    hb = np.array([0, 5, 10, 15, 20, 25, 30, 40, 60, 80, 120, 1e9])
    zb = np.array([-1e9, -3, 0, 2, 5, 10, 15, 20, 30, 1e9])
    hz, he, op = horiz.cpu().numpy(), height.cpu().numpy(), opa.cpu().numpy()
    stats = dict(run=run.name, n_gaussians=N, camera_height_m=hcam,
                 horiz_hist_w={f'{hb[k]:g}-{hb[k + 1]:g}': float(op[(hz >= hb[k]) & (hz < hb[k + 1])].sum() / op.sum())
                               for k in range(len(hb) - 1)},
                 height_hist_w={f'{zb[k]:g}-{zb[k + 1]:g}': float(op[(he >= zb[k]) & (he < zb[k + 1])].sum() / op.sum())
                                for k in range(len(zb) - 1)},
                 variants={})
    band = (height >= -BELOW) & (height <= ABOVE)
    rules = {f'height band -{BELOW:g}..{ABOVE:g} m only': band}
    for r in a.radii:
        rules[f'radius {r:g} m + band'] = band & (horiz <= r)
    variants = [('3DGS', sp)]
    for name, keep in rules.items():
        stats['variants'][name] = dict(dropped=int((~keep).sum()), dropped_frac=float((~keep).float().mean()),
                                       dropped_opacity_frac=float(opa[~keep].sum() / opa.sum()))
        variants.append((name, subset(sp, keep)))
    print(json.dumps(stats, indent=1), flush=True)
    del horiz, height, hz, he, op

    maps = cv2.initUndistortRectifyMap(K, np.array([cal['k1'], cal['k2'], 0, 0, 0.0]), None, K, (W, H), cv2.CV_32FC1)
    valid = cv2.remap(np.full((H, W), 255, np.uint8), maps[0], maps[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) == 255
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hood, _ = G.hood_mask(G.load_images([data / 'images' / f'{ts[i]}.jpg' for i in np.linspace(0, n - 1, 200).astype(int)], maps), valid, p)
    mask = valid & ~hood
    z = np.load(sorted((ROOT / 'outputs' / 'cache' / 'sky').glob(f'track{track}_*.npz'))[0])
    fb, bits = H * W // 8, z['bits']
    sky_of = lambda i: np.unpackbits(bits[i * fb:(i + 1) * fb]).reshape(H, W).astype(bool)   # noqa: E731
    psnr = {v[0]: [] for v in variants}
    tids = np.nonzero(test)[0]
    tids = tids[np.linspace(0, len(tids) - 1, 40).astype(int)]
    Kf = torch.tensor(K, dtype=torch.float32, device=dev)
    with torch.no_grad():
        for i in tids:
            gt = torch.from_numpy(G.load_images([data / 'images' / f'{ts[i]}.jpg'], maps)[0]).to(dev).float() / 255
            mo = torch.from_numpy(mask & ~sky_of(i)).to(dev)
            nb = [j for j in (i - 1, i + 1) if 0 <= j < n and not test[j]]
            e = ck['expo'][nb].mean(0)
            for name, model in variants:
                img, _, _ = rend(model, c2w[i], Kf, W, H, sh, bg, aa)
                se = (G.apply_expo(img[..., :3], e).clamp(0, 1) - gt) ** 2
                psnr[name].append(float(-10 * torch.log10(se[mo].mean())))
    stats['driver_psnr_nonsky'] = {k_: float(np.mean(v)) for k_, v in psnr.items()}
    print(json.dumps(stats['driver_psnr_nonsky'], indent=1), flush=True)

    # renders: oblique viewer-like view + bird's-eye at the diag_topdown places; one overview of the whole route
    s2 = 0.4
    w2, h2 = int(W * s2) // 2 * 2, int(H * s2) // 2 * 2
    K2 = torch.tensor(K, dtype=torch.float32, device=dev)
    K2[:2] *= s2
    ups, fwds, rights = G.route_frames(c2w)
    locs = [n // 4]
    for _ in range(2):
        dmin = np.min(np.linalg.norm(C[:, None, :] - C[locs][None], axis=2), axis=1)
        locs.append(int(np.argmax(dmin)))
    show = [variants[0]] + variants[2:5]     # 3DGS + the first three radii
    for li, i in enumerate(locs):
        up, f, right = ups[i], fwds[i], rights[i]
        T = C[i] + 10.0 * f - hcam * up
        cams = [('oblique 30 m back, 25 m up', look(T - 30.0 * f + 25.0 * up, 30.0 * f - 25.0 * up, right)),
                ("bird's-eye 60 m", look(T + 60.0 * up, -up, right))]
        rows = []
        with torch.no_grad():
            for name, model in show:
                rows.append(np.concatenate([label(to8(rend(model, cc, K2, w2, h2, sh, bg, aa)[0]), f'{name}  {cn}')
                                            for cn, cc in cams], 1))
        cv2.imwrite(str(out / f'place_{li}_frame{i:05d}.jpg'), np.concatenate(rows, 0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    up = ups.mean(0)
    up /= np.linalg.norm(up)
    ctr = C.mean(0)
    ext = float(np.linalg.norm(C - ctr, axis=1).max())
    f0 = fwds[0]
    right0 = np.cross(-up, f0)
    mo_ = look(ctr - 1.2 * ext * f0 + 1.2 * ext * up, 1.2 * ext * f0 - 1.2 * ext * up, right0)
    with torch.no_grad():
        ims = [label(to8(rend(model, mo_, K2, w2, h2, sh, bg, aa)[0]), f'{name}  overview') for name, model in show]
    cv2.imwrite(str(out / 'overview.jpg'), np.concatenate([np.concatenate(ims[:2], 1), np.concatenate(ims[2:], 1)], 0)[..., ::-1],
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    stats['seconds'] = time.time() - t_all
    json.dump(stats, open(out / 'stats.json', 'w'), indent=1)

    fig, ax = plt.subplots(1, 3, figsize=(20, 5))
    k = list(stats['horiz_hist_w'])
    ax[0].bar(range(len(k)), [stats['horiz_hist_w'][x] for x in k])
    ax[0].set_xticks(range(len(k)), k, rotation=40)
    ax[0].set_xlabel('horizontal distance to the route [m]')
    ax[0].set_ylabel('share of the opacity')
    k = list(stats['height_hist_w'])
    ax[1].bar(range(len(k)), [stats['height_hist_w'][x] for x in k], color='tab:green')
    ax[1].set_xticks(range(len(k)), k, rotation=40)
    ax[1].set_xlabel('height above the road [m]')
    names = list(stats['driver_psnr_nonsky'])
    v = [stats['driver_psnr_nonsky'][x] for x in names]
    ax[2].bar(range(len(v)), v, color='tab:orange')
    ax[2].set_xticks(range(len(v)), names, rotation=30, ha='right')
    for xx, vv in enumerate(v):
        ax[2].text(xx, vv, f'{vv:.2f}', ha='center', va='bottom')
    ax[2].set_ylim(min(v) - 1, max(v) + 0.5)
    ax[2].set_ylabel('driver-view PSNR, non-sky, 40 held-out [dB]')
    for x_ in ax:
        x_.grid(alpha=0.3)
    fig.suptitle(f'{run.name}: where the Gaussians are relative to the road, and the cost of cutting them')
    fig.tight_layout()
    fig.savefig(out / 'stats.png', dpi=110)
    print('->', out, flush=True)


if __name__ == '__main__':
    main()
