#!/usr/bin/env python3
"""Diagnostic (GPU): are the dark "leaf streaks" around the roadside trees depth needles -- Gaussians that are long
along the training viewing direction -- and does squashing them (diag/needle_geometry.py) remove the streaks
without hurting the driver view?

Measures per Gaussian (view_scatter / view_axis / extents of diag/needle_geometry.py): mean training viewing axis e,
view concentration l1, extent along e (sd) and the visible extent perpendicular to it (sp); ratio = sd / sp.
Reports opacity-weighted histograms per height class, driver-view PSNR (40 held-out frames, non-sky) per variant, and
renders at the diag_topdown places: oblique (30 m back, 25 m up), bird's-eye 60 m, side view (25 m to the right,
8 m up) for the source, the squash variants, and the needles alone.

  docker/run.sh python3 diag/diag_needles.py outputs/run/<run> [--step 2]
      -> outputs/cache/diag/needles_<run>/{place_*.jpg, stats.json, stats.png}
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
from gsplat_route_crop import route_geometry, camera_height  # noqa: E402
from needle_geometry import view_scatter, view_axis, extents, squash  # noqa: E402
from diag_topdown import look, rend, subset, to8, label, dev  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--step', type=int, default=2, help='view scatter: every step-th training frame')
    ap.add_argument('--min-height', type=float, default=0.5, help='height gate of the gated variants [m above road]')
    a = ap.parse_args()
    t_all = time.time()
    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    out = ROOT / 'outputs' / 'cache' / 'diag' / f'needles_{run.name}'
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
    ids = train_ids[::a.step]
    csum, S = view_scatter(sp, c2w, ids, K, W, H, aa)
    e, l1 = view_axis(csum, S)
    del S
    sd, spp = extents(sp, e)
    ratio = sd / spp.clamp_min(1e-9)
    t_geom = time.time() - t0
    _, height = route_geometry(sp['means'], c2w, hcam)
    opa = torch.sigmoid(sp['opacities'])
    seen = csum > 0
    print(f'view scatter over {len(ids)} frames + extents: {t_geom:.0f} s; seen {seen.float().mean():.3f}', flush=True)

    with torch.no_grad():
        wgt = opa * seen

        def wfrac(m, base=None):
            b = wgt if base is None else wgt * base
            return float((b * m).sum() / b.sum().clamp_min(1e-12))

        def wq(x, qs, m=None):
            mm = seen if m is None else seen & m
            xx, ww = x[mm].float().cpu().numpy(), wgt[mm].cpu().numpy()
            if len(xx) == 0:
                return [None] * len(qs)
            o = np.argsort(xx)
            cw = np.cumsum(ww[o]) / ww.sum()
            return [float(xx[o][min(len(xx) - 1, np.searchsorted(cw, q))]) for q in qs]

        classes = {'ground (< 0.5 m)': height < 0.5, '0.5-3 m': (height >= 0.5) & (height < 3),
                   '3-20 m': height >= 3}
        stats = dict(run=run.name, track=track, n_gaussians=N, camera_height_m=hcam, frames=len(ids),
                     seen_frac=float(seen.float().mean()),
                     ratio_quantiles_w=dict(zip(['p50', 'p90', 'p99'], wq(ratio, [0.5, 0.9, 0.99]))),
                     conc_l1_quantiles_w=dict(zip(['p10', 'p50', 'p90'], wq(l1, [0.1, 0.5, 0.9]))),
                     classes={})
        for cn, cm in classes.items():
            stats['classes'][cn] = dict(
                opacity_share=wfrac(cm), count=int((seen & cm).sum()),
                ratio_gt2=wfrac(ratio > 2, cm), ratio_gt3=wfrac(ratio > 3, cm), ratio_gt5=wfrac(ratio > 5, cm),
                ratio_gt10=wfrac(ratio > 10, cm),
                sd_of_ratio_gt3_quantiles_m=dict(zip(['p50', 'p90', 'p99'], wq(sd, [0.5, 0.9, 0.99], cm & (ratio > 3)))),
                conc_l1_median=wq(l1, [0.5], cm)[0])
        print(json.dumps(stats, indent=1), flush=True)

        # variants
        def sq(k, gate):
            alpha = torch.where(seen & gate & (ratio > k), (k / ratio).clamp(max=1), torch.ones_like(ratio))
            scl, qts, err = squash(sp, e, alpha)
            return {**sp, 'scales': scl, 'quats': qts}, int((alpha < 1).sum()), err

        hg = height >= a.min_height
        variants = [('3DGS', sp, 0)]
        stats['variants'] = {}
        for name, k, gate in [(f'squash k=3, >{a.min_height:g} m', 3.0, hg), (f'squash k=2, >{a.min_height:g} m', 2.0, hg),
                              (f'squash k=1, >{a.min_height:g} m', 1.0, hg), ('squash k=2, all heights', 2.0, torch.ones_like(hg))]:
            m, cnt, err = sq(k, gate)
            variants.append((name, m, cnt))
            stats['variants'][name] = dict(changed=cnt, changed_frac=cnt / N, recon_rel_err_max=err)
            print(f'{name}: {cnt:,} squashed, reconstruction err {err:.2e}', flush=True)
        needle = seen & hg & (ratio > 3)
        variants.append((f'needles deleted (ratio>3, >{a.min_height:g} m)', subset(sp, ~needle), int(needle.sum())))
        stats['variants'][variants[-1][0]] = dict(changed=int(needle.sum()), changed_frac=float(needle.float().mean()))
        needles_only = subset(sp, needle)

    # driver view on held-out frames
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
            for name, model, _ in variants:
                img, _, _ = rend(model, c2w[i], Kf, W, H, sh, bg, aa)
                se = (G.apply_expo(img[..., :3], ex).clamp(0, 1) - gt) ** 2
                psnr[name].append(float(-10 * torch.log10(se[mo].mean())))
                psnr_all[name].append(float(-10 * torch.log10(se[ma].mean())))
    stats['driver_psnr_nonsky'] = {k_: float(np.mean(v)) for k_, v in psnr.items()}
    stats['driver_psnr_all'] = {k_: float(np.mean(v)) for k_, v in psnr_all.items()}
    print(json.dumps(stats['driver_psnr_nonsky'], indent=1), flush=True)

    # renders
    s2 = 0.4
    w2, h2 = int(W * s2) // 2 * 2, int(H * s2) // 2 * 2
    K2 = torch.tensor(K, dtype=torch.float32, device=dev)
    K2[:2] *= s2
    ups, fwds, rights = G.route_frames(c2w)
    locs = [n // 4]
    for _ in range(2):
        dmin = np.min(np.linalg.norm(C[:, None, :] - C[locs][None], axis=2), axis=1)
        locs.append(int(np.argmax(dmin)))
    show = [variants[0], variants[2], variants[3], variants[5], ('needles alone (ratio>3)', needles_only, 0)]
    for li, i in enumerate(locs):
        up, f, right = ups[i], fwds[i], rights[i]
        T = C[i] + 10.0 * f - hcam * up
        cams = [('oblique', look(T - 30.0 * f + 25.0 * up, 30.0 * f - 25.0 * up, right)),
                ("bird's-eye 60 m", look(T + 60.0 * up, -up, right)),
                ('side 25 m', look(T + 25.0 * right + 8.0 * up, -25.0 * right - 8.0 * up, f))]
        rows = []
        with torch.no_grad():
            for name, model, _ in show:
                rows.append(np.concatenate([label(to8(rend(model, cc, K2, w2, h2, sh, bg, aa)[0]), f'{name}  {cn}')
                                            for cn, cc in cams], 1))
        cv2.imwrite(str(out / f'place_{li}_frame{i:05d}.jpg'), np.concatenate(rows, 0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    stats['seconds'] = dict(geometry=t_geom, total=time.time() - t_all)
    json.dump(stats, open(out / 'stats.json', 'w'), indent=1)

    fig, ax = plt.subplots(1, 3, figsize=(20, 5))
    rb = np.array([0, 1, 1.5, 2, 3, 5, 10, 30, 1e9])
    for cn, cm in classes.items():
        m = (seen & cm).cpu().numpy()
        r_, w_ = ratio.cpu().numpy()[m], wgt.cpu().numpy()[m]
        hh = [w_[(r_ >= rb[k]) & (r_ < rb[k + 1])].sum() / max(w_.sum(), 1e-12) for k in range(len(rb) - 1)]
        ax[0].plot(range(len(hh)), hh, 'o-', label=cn)
    ax[0].set_xticks(range(len(rb) - 1), [f'{rb[k]:g}-{rb[k + 1]:g}' for k in range(len(rb) - 1)], rotation=30)
    ax[0].set_xlabel('extent along the training view / visible extent')
    ax[0].set_ylabel('share of the opacity in the class')
    ax[0].legend()
    lb = np.linspace(0, 1, 21)
    m = seen.cpu().numpy()
    ax[1].hist(l1.cpu().numpy()[m], bins=lb, weights=wgt.cpu().numpy()[m], color='tab:green')
    ax[1].set_xlabel('view concentration l1 (1 = all training views along one axis)')
    ax[1].set_ylabel('opacity')
    names = list(stats['driver_psnr_nonsky'])
    v = [stats['driver_psnr_nonsky'][x] for x in names]
    ax[2].bar(range(len(v)), v, color='tab:orange')
    ax[2].set_xticks(range(len(v)), names, rotation=25, ha='right')
    for xx, vv in enumerate(v):
        ax[2].text(xx, vv, f'{vv:.2f}', ha='center', va='bottom')
    ax[2].set_ylim(min(v) - 1, max(v) + 0.5)
    ax[2].set_ylabel('driver-view PSNR, non-sky, 40 held-out [dB]')
    for x_ in ax:
        x_.grid(alpha=0.3)
    fig.suptitle(f'{run.name}: depth needles (long along the training view) and the cost of squashing them')
    fig.tight_layout()
    fig.savefig(out / 'stats.png', dpi=110)
    print('->', out, flush=True)


if __name__ == '__main__':
    main()
