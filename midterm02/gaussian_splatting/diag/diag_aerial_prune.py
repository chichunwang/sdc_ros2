#!/usr/bin/env python3
"""Diagnostic (GPU): can the blurry blobs that a GS9e model shows from above, over places no training camera really
saw (the fused LoGeR cloud is empty there), be pruned without hurting the driver view?

For every Gaussian:
  tr        mean blending weight per training frame (every `--step`-th training frame, half resolution)
  top_all   mean blending weight per aerial pseudo view (same sampler as the GS8/GS9 top-down loss, 1/4 resolution)
  top_empty the same, only over aerial pixels where the fused cloud of the training frames is empty (alpha < 0.02):
            the pixels the top-down loss never supervised
A Gaussian with top_empty >> tr matters to the aerial views (where nothing tells it what to be) much more than to
the images it was trained on. Variants remove the Gaussians with top_empty / tr above a threshold; each is scored by
driver-view masked PSNR (40 held-out frames), bird's-eye agreement with the held-out-frame cloud (independent of the
training target) and the bird's-eye alpha on pixels where neither cloud has points.

  docker/run.sh python3 diag/diag_aerial_prune.py outputs/run/<run> [--views 400]
      -> outputs/cache/diag/aerial_prune_<run>/{birdseye_*.jpg, orbit60_*.jpg, stats.json, stats.png}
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
from diag_topdown import look, rend, subset, to8, label, dev  # noqa: E402


def contribution(sp, vm, K, w, h, aa, pix_mask=None):
    """sum_px T_i alpha_i over the image (or over pix_mask) for every Gaussian; vm = world-to-camera."""
    from gsplat import rasterization
    col = torch.zeros(len(sp['means']), 1, device=dev, requires_grad=True)
    out, _, _ = rasterization(
        means=sp['means'], quats=sp['quats'], scales=torch.exp(sp['scales']),
        opacities=torch.sigmoid(sp['opacities']), colors=col, viewmats=vm[None], Ks=K[None], width=w,
        height=h, packed=False, rasterize_mode='antialiased' if aa else 'classic')
    (out[0, ..., 0] if pix_mask is None else out[0, ..., 0] * pix_mask).sum().backward()
    return col.grad[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--step', type=int, default=4, help='training frames: every step-th')
    ap.add_argument('--views', type=int, default=400, help='aerial pseudo views')
    a = ap.parse_args()
    t_all = time.time()
    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    out = ROOT / 'outputs' / 'cache' / 'diag' / f'aerial_prune_{run.name}'
    out.mkdir(parents=True, exist_ok=True)
    ti = json.load(open(run / 'test_info.json'))
    ck = torch.load(run / 'ckpt.pt', map_location=dev, weights_only=False)
    track = ck['track']
    p = {**G.PARAMS, **G.TRACKS[track].get('params', {}), **ck['params']}
    sp = {k: v.detach() for k, v in ck['splats'].items()}
    sh, bg, aa = p['sh_degree'], ck['bg'], p.get('antialiased', False)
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
    C = c2w[:, :3, 3]
    test = np.arange(n) % p['test_every'] == 0
    train_ids = np.nonzero(~test)[0]
    N = len(sp['means'])
    print(f'{run.name}: track {track}, {N:,} Gaussians', flush=True)

    maps = cv2.initUndistortRectifyMap(K, np.array([cal['k1'], cal['k2'], 0, 0, 0.0]), None, K, (W, H), cv2.CV_32FC1)
    valid = cv2.remap(np.full((H, W), 255, np.uint8), maps[0], maps[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) == 255
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hood, _ = G.hood_mask(G.load_images([data / 'images' / f'{ts[i]}.jpg' for i in np.linspace(0, n - 1, 200).astype(int)], maps), valid, p)
    mask = valid & ~hood
    z = np.load(sorted((ROOT / 'outputs' / 'cache' / 'sky').glob(f'track{track}_*.npz'))[0])
    fb, bits = H * W // 8, z['bits']
    sky_of = lambda i: np.unpackbits(bits[i * fb:(i + 1) * fb]).reshape(H, W).astype(bool)   # noqa: E731
    plys = [data / 'raw_ply' / f'{t}.ply' for t in ts]

    # 1. training contribution
    t0 = time.time()
    Kv = torch.tensor(K, dtype=torch.float32, device=dev)
    Kv[:2] *= 0.5
    tr = torch.zeros(N, device=dev)
    fr = train_ids[::a.step]
    for i in fr:
        tr += contribution(sp, torch.linalg.inv(torch.tensor(c2w[i], dtype=torch.float32, device=dev)), Kv, W // 2, H // 2, aa)
    tr /= len(fr)
    print(f'training contribution: {len(fr)} frames ({time.time() - t0:.0f} s)', flush=True)

    # 2. aerial pseudo views exactly as the GS8/GS9 loss samples them; targets: clouds of training / held-out frames
    cx, crgb, _, _ = G.fused_cloud(plys, train_ids[::p['topdown_step']], c2w, K, cam, mask, p, sky_of,
                                   p['topdown_voxel'], p['topdown_min_frames'])
    ups, fwds, rights = G.route_frames(c2w)
    hcam = G.road_height(cx, c2w, ups, fwds)
    cl_tr = G.cloud_splats(cx, crgb, p['topdown_voxel'], dev)
    tx, trgb, _, _ = G.fused_cloud(plys, np.nonzero(test)[0], c2w, K, cam, mask, p, sky_of, 0.05, 3)
    cl_te = G.cloud_splats(tx, trgb, 0.05, dev)
    st_ = max(1, int(round(1 / p['topdown_scale'])))
    wt, ht = W // st_, H // st_
    Kt = torch.tensor(K, dtype=torch.float32, device=dev)
    Kt[:2] /= st_
    rng = np.random.default_rng(1234)
    top_all = torch.zeros(N, device=dev)
    top_empty = torch.zeros(N, device=dev)
    t0 = time.time()
    for _ in range(a.views):
        j = int(train_ids[rng.integers(len(train_ids))])
        el = math.radians(rng.uniform(*p['topdown_elev']))
        dd = rng.uniform(*p['topdown_dist'])
        yaw = rng.uniform(0, 2 * math.pi)
        up_, f_, r_ = ups[j], fwds[j], rights[j]
        T = C[j] + rng.uniform(*p['topdown_ahead']) * f_ - hcam * up_ + rng.uniform(-p['topdown_lateral'], p['topdown_lateral']) * r_
        fy = math.cos(yaw) * f_ + math.sin(yaw) * r_
        Cc = T - dd * math.cos(el) * fy + dd * math.sin(el) * up_
        vm = torch.linalg.inv(torch.tensor(G.look_at(Cc, T, np.cross(-up_, fy)), dtype=torch.float32, device=dev))
        with torch.no_grad():
            _, ca, _ = G.render(cl_tr, vm, Kt, wt, ht, 0, bg, mode='RGB')
        empty = (ca[..., 0] < 0.02).float()
        top_all += contribution(sp, vm, Kt, wt, ht, aa)
        top_empty += contribution(sp, vm, Kt, wt, ht, aa, empty)
    top_all /= a.views
    top_empty /= a.views
    print(f'aerial contribution: {a.views} views ({time.time() - t0:.0f} s)', flush=True)

    opa = torch.sigmoid(sp['opacities'])
    smax = torch.exp(sp['scales']).max(1).values
    ratio = top_empty / tr.clamp_min(1e-6)
    stats = dict(run=run.name, n_gaussians=N, training_frames=len(fr), aerial_views=a.views, camera_height_m=hcam,
                 aerial_mass_on_empty=float(top_empty.sum() / top_all.sum()))
    # top-k contributors to the empty aerial pixels: what are they?
    k = torch.argsort(top_empty, descending=True)
    cum = torch.cumsum(top_empty[k], 0) / top_empty.sum()
    k50 = k[: int((cum < 0.5).sum()) + 1]
    stats['empty_top50pct'] = dict(
        count=len(k50), scale_max_median_m=float(smax[k50].median()), opacity_median=float(opa[k50].median()),
        tr_median=float(tr[k50].median()), tr_median_all=float(tr[tr > 0].median()),
        ratio_median=float(ratio[k50].median()))
    print(json.dumps(stats, indent=1), flush=True)

    # 3. prune variants by ratio threshold
    variants = [('3DGS', sp)]
    thr = [100.0, 30.0, 10.0, 3.0, 1.0]
    pr = {}
    for t in thr:
        drop = (ratio > t) & (top_empty > 0)
        pr[t] = dict(dropped=int(drop.sum()), dropped_aerial_empty_mass=float(top_empty[drop].sum() / top_empty.sum()),
                     dropped_training_mass=float(tr[drop].sum() / tr.sum()))
        variants.append((f'pruned ratio>{t:g}', subset(sp, ~drop)))
    stats['prune'] = {str(k_): v for k_, v in pr.items()}
    print(json.dumps(stats['prune'], indent=1), flush=True)

    # 4. driver view, 40 held-out frames
    psnr = {v[0]: [] for v in variants}
    tids = np.nonzero(test)[0]
    tids = tids[np.linspace(0, len(tids) - 1, 40).astype(int)]
    Kf = torch.tensor(K, dtype=torch.float32, device=dev)
    with torch.no_grad():
        for i in tids:
            gt = torch.from_numpy(G.load_images([data / 'images' / f'{ts[i]}.jpg'], maps)[0]).to(dev).float() / 255
            mk = torch.from_numpy(mask & ~sky_of(i)).to(dev)
            nb = [j for j in (i - 1, i + 1) if 0 <= j < n and not test[j]]
            e = ck['expo'][nb].mean(0)
            for name, model in variants:
                img, _, _ = rend(model, c2w[i], Kf, W, H, sh, bg, aa)
                img = G.apply_expo(img[..., :3], e)
                psnr[name].append(float(-10 * torch.log10(((img.clamp(0, 1) - gt) ** 2)[mk].mean())))
    stats['driver_view_masked_psnr'] = {k_: float(np.mean(v)) for k_, v in psnr.items()}

    # 5. bird's-eye at the diag_topdown places (40 m up) + 60 deg orbit view; agreement with the held-out cloud
    s2 = 0.4
    w2, h2 = int(W * s2) // 2 * 2, int(H * s2) // 2 * 2
    K2 = torch.tensor(K, dtype=torch.float32, device=dev)
    K2[:2] *= s2
    locs = [n // 4]
    for _ in range(2):
        dmin = np.min(np.linalg.norm(C[:, None, :] - C[locs][None], axis=2), axis=1)
        locs.append(int(np.argmax(dmin)))
    agree = {v[0]: [] for v in variants}
    empty_alpha = {v[0]: [] for v in variants}
    for li, i in enumerate(locs):
        up, f, right = ups[i], fwds[i], rights[i]
        T = C[i] + 10.0 * f - hcam * up
        cams = [look(T + 40.0 * up, -up, right)]
        er = math.radians(60)
        Cc = T - 12.0 * math.cos(er) * f + 12.0 * math.sin(er) * up
        cams.append(look(Cc, T - Cc, right))
        for ci, mb in enumerate(cams):
            ims = []
            with torch.no_grad():
                cimg, calpha, _ = rend(cl_te, mb, K2, w2, h2, 0, bg, aa)
                _, ca2, _ = rend(cl_tr, mb, K2, w2, h2, 0, bg, aa)
                dense = calpha > 0.95
                none_ = (ca2 < 0.02) & (calpha < 0.02)
                for name, model in variants:
                    img, al_, _ = rend(model, mb, K2, w2, h2, sh, bg, aa)
                    if ci == 0:
                        agree[name].append(float(-10 * torch.log10(((img[..., :3].clamp(0, 1) - cimg[..., :3].clamp(0, 1)) ** 2)[dense].mean())))
                        empty_alpha[name].append(float(al_[none_].mean()) if none_.any() else 0.0)
                    ims.append(label(to8(img), name))
                ims.append(label(to8(cimg), 'held-out-frame cloud'))
            ims += [np.zeros_like(ims[0])] * (-len(ims) % 4)
            grid = np.concatenate([np.concatenate(ims[r:r + 4], 1) for r in range(0, len(ims), 4)], 0)
            cv2.imwrite(str(out / f'{"birdseye" if ci == 0 else "orbit60"}_{li}_frame{i:05d}.jpg'), grid[..., ::-1],
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
    stats['birdseye_psnr_vs_testcloud'] = {k_: float(np.mean(v)) for k_, v in agree.items()}
    stats['birdseye_alpha_where_no_cloud'] = {k_: float(np.mean(v)) for k_, v in empty_alpha.items()}
    stats['seconds'] = time.time() - t_all
    json.dump(stats, open(out / 'stats.json', 'w'), indent=1)
    print(json.dumps(stats, indent=1), flush=True)

    names = [v[0] for v in variants]
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for x_, key, yl in ((ax[0], 'driver_view_masked_psnr', 'driver-view PSNR [dB] (40 held-out)'),
                        (ax[1], 'birdseye_psnr_vs_testcloud', "bird's-eye PSNR vs held-out cloud [dB]"),
                        (ax[2], 'birdseye_alpha_where_no_cloud', "bird's-eye alpha where no cloud (lower = cleaner)")):
        v = [stats[key][k_] for k_ in names]
        x_.bar(range(len(v)), v, color='tab:blue')
        x_.set_xticks(range(len(v)), [s.replace('pruned ', '') for s in names], rotation=30)
        for xx, vv in enumerate(v):
            x_.text(xx, vv, f'{vv:.2f}', ha='center', va='bottom')
        x_.set_ylabel(yl)
        lo = min(v)
        x_.set_ylim(lo - (abs(lo) * 0.05 + 0.05) if 'psnr' in key else 0, None)
        x_.grid(alpha=0.3)
    fig.suptitle(f'{run.name}: pruning Gaussians that matter to unsupervised aerial pixels more than to training views')
    fig.tight_layout()
    fig.savefig(out / 'stats.png', dpi=110)
    print('->', out, flush=True)


if __name__ == '__main__':
    main()
