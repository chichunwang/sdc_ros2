#!/usr/bin/env python3
"""Diagnostic (GPU): is the translucent veil over the Track2 road (seen from 30-90 deg) made of Gaussians that float in
space the LoGeR depth says is empty?

Hypothesis: all training cameras look forward along the road. Near the direction of travel (the focus of expansion)
forward motion gives almost no parallax, so the depth of canopy / far facade Gaussians is weakly constrained (the
LoGeR depth loss is weak, depth_w = 0.05, and only where the rendered alpha > 0.5). A canopy Gaussian slid towards the
camera along its ray still looks right from the car, but hangs 2-5 m above the road: a veil from above.

Free-space test (no training, no new data): LoGeR gives a depth per pixel in every frame. If a Gaussian centre projects
into frame i at depth z_g while LoGeR saw a surface at z_L > z_g / (1 - m) on that pixel (minimum over a 3x3 block of
`--cell` px cells, so a thin foreground object never counts against a background), the Gaussian sits in space that
frame saw through. Count over every `--step`-th training frame:
  n_obs    frames where the centre is in view with LoGeR depth on its pixel
  n_front  of these, frames where it is in front of the LoGeR surface by more than the margin m
Floater: n_obs >= 5 and n_front >= f * n_obs. Variants by (m, f); a row "floaters only" shows what would be removed.
Scores as diag_sky_painters.py: driver-view PSNR on 40 held-out frames (non-sky and all pixels), bird's-eye PSNR vs the
held-out-frame cloud, bird's-eye alpha where neither cloud has points; renders at the diag_topdown.py places.

  docker/run.sh python3 diag/diag_freespace.py outputs/run/<run> [--step 2]
      -> outputs/cache/diag/freespace_<run>/{orbit_*.jpg, stats.json, stats.png}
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

MARGINS = (0.2, 0.35, 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--step', type=int, default=2, help='training frames: every step-th')
    ap.add_argument('--cell', type=int, default=8, help='LoGeR depth map cell [px]')
    a = ap.parse_args()
    t_all = time.time()
    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    out = ROOT / 'outputs' / 'cache' / 'diag' / f'freespace_{run.name}'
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
    kd = np.ones((p['sky_dilate'], p['sky_dilate']), np.uint8)

    # 1. free-space evidence
    t0 = time.time()
    s = a.cell
    hc, wc = (H + s - 1) // s, (W + s - 1) // s
    means = sp['means']
    n_obs = torch.zeros(N, dtype=torch.int32, device=dev)
    n_front = {m: torch.zeros(N, dtype=torch.int32, device=dev) for m in MARGINS}
    fx, fy, cx_, cy_ = (float(v) for v in (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    fr = train_ids[::a.step]
    pts_per_frame = []
    for i in fr:
        sky = cv2.dilate(sky_of(i).astype(np.uint8), kd) > 0
        ui, vi, zz, _, _ = G.loger_frame(plys[i], K, cam, p, mask, sky)
        pts_per_frame.append(len(zz))
        zm = np.full((hc, wc), np.inf, np.float32)
        np.minimum.at(zm, (vi // s, ui // s), zz.astype(np.float32))
        zm = cv2.erode(zm, np.ones((3, 3), np.uint8))          # min over 3x3 cells
        zt = torch.from_numpy(zm).to(dev)
        w2c = torch.linalg.inv(torch.tensor(c2w[i], dtype=torch.float32, device=dev))
        pc = means @ w2c[:3, :3].T + w2c[:3, 3]
        zg = pc[:, 2]
        u = fx * pc[:, 0] / zg + cx_
        v = fy * pc[:, 1] / zg + cy_
        ok = (zg > 0.5) & (zg < p['max_depth']) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx = torch.nonzero(ok)[:, 0]
        zl = zt[(v[idx] / s).long(), (u[idx] / s).long()]
        has = torch.isfinite(zl)
        idx, zl = idx[has], zl[has]
        n_obs[idx] += 1
        for m in MARGINS:
            n_front[m][idx[zg[idx] < (1 - m) * zl]] += 1
    t_fs = time.time() - t0
    print(f'free-space evidence: {len(fr)} frames, median {int(np.median(pts_per_frame))} LoGeR points/frame '
          f'({t_fs:.0f} s)', flush=True)

    opa = torch.sigmoid(sp['opacities'])
    smax = torch.exp(sp['scales']).max(1).values
    rules = {}
    for m, f in ((0.35, 0.5), (0.2, 0.5), (0.35, 0.3), (0.5, 0.5)):
        rules[f'm{m:g} f{f:g}'] = (n_obs >= 5) & (n_front[m].float() >= f * n_obs.float())
    stats = dict(run=run.name, n_gaussians=N, frames=len(fr), cell_px=s,
                 loger_points_per_frame_median=int(np.median(pts_per_frame)),
                 frac_with_evidence=float((n_obs >= 5).float().mean()), variants={})
    for name, drop in rules.items():
        stats['variants'][name] = dict(dropped=int(drop.sum()), dropped_frac=float(drop.float().mean()),
                                       opacity_median=float(opa[drop].median()) if drop.any() else None,
                                       scale_max_median_m=float(smax[drop].median()) if drop.any() else None)
    print(json.dumps(stats, indent=1), flush=True)
    variants = [('3DGS', sp)] + [(k_, subset(sp, ~d_)) for k_, d_ in rules.items()]
    only = ('floaters only (m0.35 f0.5)', subset(sp, rules['m0.35 f0.5']))
    del n_obs, n_front

    # 2. driver view, 40 held-out frames
    ps_obj = {v[0]: [] for v in variants}
    ps_all = {v[0]: [] for v in variants}
    tids = np.nonzero(test)[0]
    tids = tids[np.linspace(0, len(tids) - 1, 40).astype(int)]
    Kf = torch.tensor(K, dtype=torch.float32, device=dev)
    with torch.no_grad():
        for i in tids:
            gt = torch.from_numpy(G.load_images([data / 'images' / f'{ts[i]}.jpg'], maps)[0]).to(dev).float() / 255
            mo = torch.from_numpy(mask & ~sky_of(i)).to(dev)
            ma = torch.from_numpy(mask).to(dev)
            nb = [j for j in (i - 1, i + 1) if 0 <= j < n and not test[j]]
            e = ck['expo'][nb].mean(0)
            for name, model in variants:
                img, _, _ = rend(model, c2w[i], Kf, W, H, sh, bg, aa)
                se = (G.apply_expo(img[..., :3], e).clamp(0, 1) - gt) ** 2
                ps_obj[name].append(float(-10 * torch.log10(se[mo].mean())))
                ps_all[name].append(float(-10 * torch.log10(se[ma].mean())))
    stats['driver_psnr_nonsky'] = {k_: float(np.mean(v)) for k_, v in ps_obj.items()}
    stats['driver_psnr_all'] = {k_: float(np.mean(v)) for k_, v in ps_all.items()}

    # 3. diag_topdown places: orbit 30/60/90 deg + bird's-eye; agreement with the held-out-frame cloud
    cx, crgb, _, _ = G.fused_cloud(plys, train_ids[::p['topdown_step']], c2w, K, cam, mask, p, sky_of,
                                   p['topdown_voxel'], p['topdown_min_frames'])
    ups, fwds, rights = G.route_frames(c2w)
    hcam = G.road_height(cx, c2w, ups, fwds)
    cl_tr = G.cloud_splats(cx, crgb, p['topdown_voxel'], dev)
    tx, trgb, _, _ = G.fused_cloud(plys, np.nonzero(test)[0], c2w, K, cam, mask, p, sky_of, 0.05, 3)
    cl_te = G.cloud_splats(tx, trgb, 0.05, dev)
    del cx, crgb, tx, trgb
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
        cams = []
        for e in (5, 30, 60, 90):
            er = math.radians(e)
            Cc = T - 12.0 * math.cos(er) * f + 12.0 * math.sin(er) * up
            cams.append((f'{e} deg', look(Cc, T - Cc, right)))
        mb = look(T + 40.0 * up, -up, right)
        cams.append(("bird's-eye 40 m", mb))
        rows = []
        with torch.no_grad():
            cimg, calpha, _ = rend(cl_te, mb, K2, w2, h2, 0, bg, aa)
            _, ca2, _ = rend(cl_tr, mb, K2, w2, h2, 0, bg, aa)
            dense = calpha > 0.95
            none_ = (ca2 < 0.02) & (calpha < 0.02)
            for name, model in variants + [only]:
                row = []
                for cn, cc in cams:
                    img, al_, _ = rend(model, cc, K2, w2, h2, sh, bg, aa)
                    row.append(label(to8(img), f'{name}  {cn}'))
                if name in agree:
                    agree[name].append(float(-10 * torch.log10(((img[..., :3].clamp(0, 1) - cimg[..., :3].clamp(0, 1)) ** 2)[dense].mean())))
                    empty_alpha[name].append(float(al_[none_].mean()) if none_.any() else 0.0)
                rows.append(np.concatenate(row, 1))
            crow = [label(to8(rend(cl_tr, cc, K2, w2, h2, 0, bg, aa)[0]), f'training-frame cloud  {cn}') for cn, cc in cams]
            rows.append(np.concatenate(crow, 1))
        cv2.imwrite(str(out / f'orbit_{li}_frame{i:05d}.jpg'), np.concatenate(rows, 0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    stats['birdseye_psnr_vs_testcloud'] = {k_: float(np.mean(v)) for k_, v in agree.items()}
    stats['birdseye_alpha_where_no_cloud'] = {k_: float(np.mean(v)) for k_, v in empty_alpha.items()}
    stats['seconds'] = dict(free_space=t_fs, total=time.time() - t_all)
    json.dump(stats, open(out / 'stats.json', 'w'), indent=1)
    print(json.dumps({k_: stats[k_] for k_ in ('driver_psnr_nonsky', 'driver_psnr_all', 'birdseye_psnr_vs_testcloud',
                                              'birdseye_alpha_where_no_cloud')}, indent=1), flush=True)

    names = [v[0] for v in variants]
    fig, ax = plt.subplots(1, 4, figsize=(24, 5.5))
    for x_, key, yl in ((ax[0], 'driver_psnr_nonsky', 'driver-view PSNR, non-sky [dB]'),
                        (ax[1], 'driver_psnr_all', 'driver-view PSNR, all pixels [dB]'),
                        (ax[2], 'birdseye_psnr_vs_testcloud', "bird's-eye PSNR vs held-out cloud [dB]"),
                        (ax[3], 'birdseye_alpha_where_no_cloud', "bird's-eye alpha where no cloud (lower = cleaner)")):
        v = [stats[key][k_] for k_ in names]
        x_.bar(range(len(v)), v, color='tab:blue')
        x_.set_xticks(range(len(v)), names, rotation=30, ha='right')
        for xx, vv in enumerate(v):
            x_.text(xx, vv, f'{vv:.2f}', ha='center', va='bottom')
        x_.set_ylabel(yl)
        lo = min(v)
        x_.set_ylim(lo - (abs(lo) * 0.03 + 0.05) if 'psnr' in key else 0, None)
        x_.grid(alpha=0.3)
    fig.suptitle(f'{run.name}: removing Gaussians in front of the LoGeR surface (free space) in most frames')
    fig.tight_layout()
    fig.savefig(out / 'stats.png', dpi=110)
    print('->', out, flush=True)


if __name__ == '__main__':
    main()
