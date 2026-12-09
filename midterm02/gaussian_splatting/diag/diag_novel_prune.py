#!/usr/bin/env python3
"""Diagnostic (GPU): ratio scan for scripts/gsplat_novel_prune.py (drop novel > ratio * tr).

Per ratio: Gaussians dropped, share of the novel-view / training weight dropped, share of the weight of the streak
boxes found by diag_streak_attrib.py (--region, the same tile coordinates) that is dropped, driver-view PSNR on 40
held-out frames (non-sky and all pixels), and renders at the diag_topdown places: oblique (30 m back, 25 m up),
bird's-eye 60 m, low oblique (20 m back, 6 m up).

  docker/run.sh python3 diag/diag_novel_prune.py outputs/run/<run> [--region PLACE VIEW X0 Y0 X1 Y1 ...]
      -> outputs/cache/diag/novel_prune_<run>/{place_*.jpg, stats.json, stats.png}
"""
import argparse
import json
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
from gsplat_route_crop import camera_height  # noqa: E402
from gsplat_novel_prune import train_contribution, novel_views, novel_contribution, VIEWS  # noqa: E402
from diag_topdown import look, rend, subset, to8, label, dev  # noqa: E402

RATIOS = (30.0, 10.0, 5.0, 3.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--ratios', type=float, nargs='+', default=list(RATIOS))
    ap.add_argument('--step', type=int, default=2)
    ap.add_argument('--exposures', type=float, nargs='*', default=[])
    ap.add_argument('--show', type=int, nargs='*', default=None, help='variant indices to render (0 = source)')
    ap.add_argument('--region', type=int, nargs=6, action='append', default=[])
    a = ap.parse_args()
    t_all = time.time()
    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    out = ROOT / 'outputs' / 'cache' / 'diag' / f'novel_prune_{run.name}'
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
    hcam = camera_height(ti, run)
    print(f'{run.name}: track {track}, {N:,} Gaussians, camera {hcam:.2f} m', flush=True)

    t0 = time.time()
    tr, expo = train_contribution(sp, c2w, train_ids[::a.step], K, W, H, aa)
    views = novel_views(c2w, train_ids, hcam, int(round(VIEWS['per_frame'] * n)), p['seed'] + 23)
    nv = novel_contribution(sp, views, K, W, H, aa)
    t_contrib = time.time() - t0
    print(f'contributions in {t_contrib:.0f} s ({len(views)} novel views)', flush=True)

    # evaluation cameras (fixed places, not the random prune views)
    s2 = 0.4
    w2, h2 = int(W * s2) // 2 * 2, int(H * s2) // 2 * 2
    K2 = torch.tensor(K, dtype=torch.float32, device=dev)
    K2[:2] *= s2
    ups, fwds, rights = G.route_frames(c2w)
    locs = [n // 4]
    for _ in range(2):
        dmin = np.min(np.linalg.norm(C[:, None, :] - C[locs][None], axis=2), axis=1)
        locs.append(int(np.argmax(dmin)))
    place_cams = []
    for i in locs:
        up, f, right = ups[i], fwds[i], rights[i]
        T = C[i] + 10.0 * f - hcam * up
        place_cams.append([('oblique', look(T - 30.0 * f + 25.0 * up, 30.0 * f - 25.0 * up, right)),
                           ("bird's-eye 60 m", look(T + 60.0 * up, -up, right)),
                           ('low oblique', look(T - 20.0 * f + 6.0 * up, 20.0 * f - 6.0 * up, right))])

    # streak boxes: per-Gaussian weight inside each box
    from gsplat import rasterization
    boxes = []
    for li, vi, x0, y0, x1, y1 in a.region:
        cc = place_cams[li][vi][1]
        msk = torch.zeros(h2, w2, device=dev)
        msk[y0:y1, x0:x1] = 1
        vm = torch.linalg.inv(torch.tensor(cc, dtype=torch.float32, device=dev))
        col = torch.zeros(N, 1, device=dev, requires_grad=True)
        o_, _, _ = rasterization(means=sp['means'], quats=sp['quats'], scales=torch.exp(sp['scales']),
                                 opacities=torch.sigmoid(sp['opacities']), colors=col, viewmats=vm[None], Ks=K2[None],
                                 width=w2, height=h2, packed=False, rasterize_mode='antialiased' if aa else 'classic')
        (o_[0, ..., 0] * msk).sum().backward()
        boxes.append((f'place{li} {place_cams[li][vi][0]} [{x0},{y0},{x1},{y1}]', col.grad[:, 0].detach()))

    stats = dict(run=run.name, track=track, n_gaussians=N, training_frames=len(train_ids[::a.step]), novel_views=len(views),
                 views=VIEWS, variants={})
    def wq(x, w, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
        o = torch.argsort(x)
        cw = torch.cumsum(w[o], 0) / w.sum()
        return {f'p{int(q * 100)}': float(x[o][min(len(x) - 1, int(torch.searchsorted(cw, torch.tensor(q, device=dev))))]) for q in qs}

    stats['exposure_quantiles'] = dict(by_training_weight=wq(expo, tr), by_novel_weight=wq(expo, nv),
                                       **{f'box {bn}': wq(expo, bw) for bn, bw in boxes})
    print(json.dumps(stats['exposure_quantiles'], indent=1), flush=True)
    rules = {f'novel > {r:g} tr': (nv > r * tr) & (nv > 0) for r in a.ratios}
    for e_ in a.exposures:
        rules[f'exposure < {e_:g}'] = expo < e_
        rules[f'exposure < {e_:g} & novel > tr'] = (expo < e_) & (nv > tr)
    variants = [('3DGS', sp)]
    for name, drop in rules.items():
        rec = dict(dropped=int(drop.sum()), dropped_frac=float(drop.float().mean()),
                   dropped_novel_mass=float(nv[drop].sum() / nv.sum()), dropped_training_mass=float(tr[drop].sum() / tr.sum()),
                   dropped_scale_max_median_m=float(torch.exp(sp['scales'][drop]).max(1).values.median()) if drop.any() else None,
                   box_weight_dropped={bn: float(bw[drop].sum() / bw.sum()) for bn, bw in boxes})
        stats['variants'][name] = rec
        variants.append((name, subset(sp, ~drop)))
        print(name, json.dumps(rec), flush=True)

    maps = cv2.initUndistortRectifyMap(K, np.array([cal['k1'], cal['k2'], 0, 0, 0.0]), None, K, (W, H), cv2.CV_32FC1)
    valid = cv2.remap(np.full((H, W), 255, np.uint8), maps[0], maps[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) == 255
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hood, _ = G.hood_mask(G.load_images([data / 'images' / f'{ts[i]}.jpg' for i in np.linspace(0, n - 1, 200).astype(int)], maps), valid, p)
    mask = valid & ~hood
    z = np.load(sorted((ROOT / 'outputs' / 'cache' / 'sky').glob(f'track{track}_*.npz'))[0])
    fb, bits = H * W // 8, z['bits']
    sky_of = lambda i: np.unpackbits(bits[i * fb:(i + 1) * fb]).reshape(H, W).astype(bool)   # noqa: E731
    psnr = {v[0]: [] for v in variants}
    psnr_all = {v[0]: [] for v in variants}
    tids = np.nonzero(test)[0]
    tids = tids[np.linspace(0, len(tids) - 1, 40).astype(int)]
    Kf = torch.tensor(K, dtype=torch.float32, device=dev)
    with torch.no_grad():
        for i in tids:
            gt = torch.from_numpy(G.load_images([data / 'images' / f'{ts[i]}.jpg'], maps)[0]).to(dev).float() / 255
            mo = torch.from_numpy(mask & ~sky_of(i)).to(dev)
            ma = torch.from_numpy(mask).to(dev)
            nb = [j for j in (i - 1, i + 1) if 0 <= j < n and not test[j]]
            ex = ck['expo'][nb].mean(0)
            for name, model in variants:
                img, _, _ = rend(model, c2w[i], Kf, W, H, sh, bg, aa)
                se = (G.apply_expo(img[..., :3], ex).clamp(0, 1) - gt) ** 2
                psnr[name].append(float(-10 * torch.log10(se[mo].mean())))
                psnr_all[name].append(float(-10 * torch.log10(se[ma].mean())))
        stats['driver_psnr_nonsky'] = {k_: float(np.mean(v)) for k_, v in psnr.items()}
        stats['driver_psnr_all'] = {k_: float(np.mean(v)) for k_, v in psnr_all.items()}
        print(json.dumps(stats['driver_psnr_nonsky'], indent=1), flush=True)

        show = variants if a.show is None else [variants[k] for k in a.show]
        for li, i in enumerate(locs):
            rows = []
            for name, model in show:
                rows.append(np.concatenate([label(to8(rend(model, cc, K2, w2, h2, sh, bg, aa)[0]), f'{name}  {cn}')
                                            for cn, cc in place_cams[li]], 1))
            cv2.imwrite(str(out / f'place_{li}_frame{i:05d}.jpg'), np.concatenate(rows, 0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    stats['seconds'] = dict(contributions=t_contrib, total=time.time() - t_all)
    json.dump(stats, open(out / 'stats.json', 'w'), indent=1)

    fig, ax = plt.subplots(1, 3, figsize=(20, 5))
    names = list(stats['variants'])
    ax[0].plot(range(len(names)), [stats['variants'][x]['dropped_novel_mass'] for x in names], 'o-', label='novel-view weight')
    ax[0].plot(range(len(names)), [stats['variants'][x]['dropped_training_mass'] for x in names], 'o-', label='training weight')
    for bn, _ in boxes:
        ax[0].plot(range(len(names)), [stats['variants'][x]['box_weight_dropped'][bn] for x in names], 's--', label=f'box {bn}')
    ax[0].set_xticks(range(len(names)), names)
    ax[0].set_ylabel('share removed')
    ax[0].legend(fontsize=7)
    ax[1].bar(range(len(names)), [stats['variants'][x]['dropped'] for x in names], color='tab:gray')
    ax[1].set_xticks(range(len(names)), names)
    ax[1].set_ylabel('Gaussians removed')
    nm = list(stats['driver_psnr_nonsky'])
    v = [stats['driver_psnr_nonsky'][x] for x in nm]
    ax[2].bar(range(len(v)), v, color='tab:orange')
    ax[2].set_xticks(range(len(v)), nm, rotation=20, ha='right')
    for xx, vv in enumerate(v):
        ax[2].text(xx, vv, f'{vv:.2f}', ha='center', va='bottom')
    ax[2].set_ylim(min(v) - 1, max(v) + 0.5)
    ax[2].set_ylabel('driver-view PSNR, non-sky, 40 held-out [dB]')
    for x_ in ax:
        x_.grid(alpha=0.3)
    fig.suptitle(f'{run.name}: novel-view prune (drop novel > ratio x training weight)')
    fig.tight_layout()
    fig.savefig(out / 'stats.png', dpi=110)
    print('->', out, flush=True)


if __name__ == '__main__':
    main()
