#!/usr/bin/env python3
"""Diagnostic (GPU): is the grey haze and the white / dark streaks that the Track2 GS9e model shows from 30-90 deg made
of "sky painters", Gaussians that in the training images mostly cover SKY pixels?

Training supervises every pixel outside the undistortion border and the hood, sky included (overcast white sky,
learnable background colour, only a weak sky-opacity loss sky_w = 0.05). On Track2 20-40 % of the sky pixels stay
covered by Gaussians (GS6 note in gsplat_scene.py). Such a Gaussian sits somewhere along a ray into the sky (above the
road, in front of a facade, in a canopy gap); from above it covers the road. gsplat_aerial_prune.py did not drop it,
because its training contribution counts the sky pixels too.

For every Gaussian (training frames: every `--step`-th, half resolution):
  tr_obj    mean blending weight per training frame over supervised non-sky pixels
  tr_sky    the same over sky pixels (SegFormer mask, as in training)
  top_all   mean blending weight per aerial pseudo view (GS8/GS9 sampler, 1/4 resolution)
  top_empty the same over aerial pixels where the fused cloud of the training frames is empty
Variants (all from the same source model):
  aerial>10            current gsplat_aerial_prune.py rule: top_empty > 10 * (tr_obj + tr_sky)
  aerial>10 + sky>k    ... or tr_sky > k * tr_obj
  aerialobj>r          top_empty > r * tr_obj (the training contribution that counts excludes the sky)
  aerialobj>10 + all   ... or top_all > 10 * tr_obj
Scores: driver-view PSNR on 40 held-out frames, non-sky pixels and all pixels (the cost of the sky being drawn by the
background colour instead); bird's-eye PSNR vs the held-out-frame cloud; bird's-eye alpha where neither cloud has
points; the share of training sky pixels covered (alpha > 0.5). Renders: 30/60/90 deg orbit + bird's-eye at the
diag_topdown.py places.

  docker/run.sh python3 diag/diag_sky_painters.py outputs/run/<run> [--views 600]
      -> outputs/cache/diag/sky_painters_<run>/{orbit_*.jpg, stats.json, stats.png}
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


def contributions(sp, vm, K, w, h, aa, masks):
    """[len(masks), N]: sum_px T_i alpha_i over each pixel mask (None = whole image); one rasterization."""
    from gsplat import rasterization
    m = len(masks)
    col = torch.zeros(len(sp['means']), m, device=dev, requires_grad=True)
    out, _, _ = rasterization(
        means=sp['means'], quats=sp['quats'], scales=torch.exp(sp['scales']),
        opacities=torch.sigmoid(sp['opacities']), colors=col, viewmats=vm[None], Ks=K[None], width=w,
        height=h, packed=False, rasterize_mode='antialiased' if aa else 'classic')
    tot = sum((out[0, ..., c] if mk is None else out[0, ..., c] * mk).sum() for c, mk in enumerate(masks))
    tot.backward()
    return col.grad.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--step', type=int, default=4, help='training frames: every step-th')
    ap.add_argument('--views', type=int, default=600, help='aerial pseudo views')
    a = ap.parse_args()
    t_all = time.time()
    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    out = ROOT / 'outputs' / 'cache' / 'diag' / f'sky_painters_{run.name}'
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
    print(f'{run.name}: track {track}, {N:,} Gaussians, sky_w {p["sky_w"]}, bg {torch.sigmoid(bg).tolist()}', flush=True)

    maps = cv2.initUndistortRectifyMap(K, np.array([cal['k1'], cal['k2'], 0, 0, 0.0]), None, K, (W, H), cv2.CV_32FC1)
    valid = cv2.remap(np.full((H, W), 255, np.uint8), maps[0], maps[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) == 255
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hood, _ = G.hood_mask(G.load_images([data / 'images' / f'{ts[i]}.jpg' for i in np.linspace(0, n - 1, 200).astype(int)], maps), valid, p)
    mask = valid & ~hood
    z = np.load(sorted((ROOT / 'outputs' / 'cache' / 'sky').glob(f'track{track}_*.npz'))[0])
    fb, bits = H * W // 8, z['bits']
    sky_of = lambda i: np.unpackbits(bits[i * fb:(i + 1) * fb]).reshape(H, W).astype(bool)   # noqa: E731
    plys = [data / 'raw_ply' / f'{t}.ply' for t in ts]

    # 1. training contribution, split into sky / non-sky pixels
    t0 = time.time()
    Kv = torch.tensor(K, dtype=torch.float32, device=dev)
    Kv[:2] *= 0.5
    w_, h_ = W // 2, H // 2
    mask_h = cv2.resize(mask.astype(np.uint8), (w_, h_), interpolation=cv2.INTER_NEAREST) > 0
    tr_obj = torch.zeros(N, device=dev)
    tr_sky = torch.zeros(N, device=dev)
    sky_cover, sky_frac = [], []
    fr = train_ids[::a.step]
    for i in fr:
        skh = cv2.resize(sky_of(i).astype(np.uint8), (w_, h_), interpolation=cv2.INTER_NEAREST) > 0
        ms = torch.from_numpy(mask_h & skh).to(dev).float()
        mo = torch.from_numpy(mask_h & ~skh).to(dev).float()
        vm = torch.linalg.inv(torch.tensor(c2w[i], dtype=torch.float32, device=dev))
        c = contributions(sp, vm, Kv, w_, h_, aa, [mo, ms])
        tr_obj += c[0]
        tr_sky += c[1]
        if ms.sum() > 0:
            with torch.no_grad():
                _, al, _ = rend(sp, c2w[i], Kv, w_, h_, 0, bg, aa)
            sky_cover.append(float((al[ms > 0] > 0.5).float().mean()))
            sky_frac.append(float(ms.sum() / mask_h.sum()))
    tr_obj /= len(fr)
    tr_sky /= len(fr)
    tr = tr_obj + tr_sky
    print(f'training contribution: {len(fr)} frames ({time.time() - t0:.0f} s); sky pixels covered (alpha > 0.5) '
          f'{np.mean(sky_cover):.3f}, sky share of the supervised pixels {np.mean(sky_frac):.3f}', flush=True)

    # 2. aerial pseudo views (GS8/GS9 sampler)
    t0 = time.time()
    cx, crgb, _, _ = G.fused_cloud(plys, train_ids[::p['topdown_step']], c2w, K, cam, mask, p, sky_of,
                                   p['topdown_voxel'], p['topdown_min_frames'])
    ups, fwds, rights = G.route_frames(c2w)
    hcam = G.road_height(cx, c2w, ups, fwds)
    cl_tr = G.cloud_splats(cx, crgb, p['topdown_voxel'], dev)
    tx, trgb, _, _ = G.fused_cloud(plys, np.nonzero(test)[0], c2w, K, cam, mask, p, sky_of, 0.05, 3)
    cl_te = G.cloud_splats(tx, trgb, 0.05, dev)
    del cx, crgb, tx, trgb
    st_ = max(1, int(round(1 / p['topdown_scale'])))
    wt, ht = W // st_, H // st_
    Kt = torch.tensor(K, dtype=torch.float32, device=dev)
    Kt[:2] /= st_
    rng = np.random.default_rng(p['seed'] + 11)
    top_all = torch.zeros(N, device=dev)
    top_empty = torch.zeros(N, device=dev)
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
            _, ca, _ = G.render(cl_tr, vm, Kt, wt, ht, 0, bg)
        c = contributions(sp, vm, Kt, wt, ht, aa, [None, (ca[..., 0] < 0.02).float()])
        top_all += c[0]
        top_empty += c[1]
    top_all /= a.views
    top_empty /= a.views
    print(f'aerial contribution: {a.views} views ({time.time() - t0:.0f} s)', flush=True)

    skyish = tr_sky > tr_obj
    stats = dict(run=run.name, n_gaussians=N, training_frames=len(fr), aerial_views=a.views, camera_height_m=hcam,
                 sky_w=p['sky_w'], bg_rgb=torch.sigmoid(bg).tolist(),
                 training_sky_pixels_covered_alpha_gt05=float(np.mean(sky_cover)),
                 training_sky_share_of_supervised_pixels=float(np.mean(sky_frac)),
                 training_mass_on_sky=float(tr_sky.sum() / tr.sum()),
                 sky_dominant=dict(count=int(skyish.sum()),
                                   aerial_mass_share=float(top_all[skyish].sum() / top_all.sum()),
                                   aerial_empty_mass_share=float(top_empty[skyish].sum() / top_empty.sum()),
                                   training_obj_mass_share=float(tr_obj[skyish].sum() / tr_obj.sum())))
    k = torch.argsort(top_all, descending=True)
    cum = torch.cumsum(top_all[k], 0) / top_all.sum()
    k50 = k[: int((cum < 0.5).sum()) + 1]
    sky_share = tr_sky / tr.clamp_min(1e-9)
    stats['aerial_top50pct'] = dict(count=len(k50), sky_share_of_training_median=float(sky_share[k50].median()),
                                    frac_sky_dominant=float(skyish[k50].float().mean()),
                                    scale_max_median_m=float(torch.exp(sp['scales'][k50]).max(1).values.median()))
    print(json.dumps(stats, indent=1), flush=True)

    base = (top_empty > 10 * tr) & (top_empty > 0)
    rules = {
        'aerial>10 (current)': base,
        'aerial>10 + sky>3': base | (tr_sky > 3 * tr_obj),
        'aerial>10 + sky>1': base | (tr_sky > tr_obj),
        'aerialobj>10': (top_empty > 10 * tr_obj) & (top_empty > 0),
        'aerialobj>10 + all>10': ((top_empty > 10 * tr_obj) & (top_empty > 0)) | (top_all > 10 * tr_obj),
    }
    variants = [('3DGS', sp)]
    stats['variants'] = {}
    for name, drop in rules.items():
        stats['variants'][name] = dict(
            dropped=int(drop.sum()), dropped_aerial_mass=float(top_all[drop].sum() / top_all.sum()),
            dropped_aerial_empty_mass=float(top_empty[drop].sum() / top_empty.sum()),
            dropped_training_obj_mass=float(tr_obj[drop].sum() / tr_obj.sum()),
            dropped_training_sky_mass=float(tr_sky[drop].sum() / tr_sky.sum()))
        variants.append((name, subset(sp, ~drop)))
    print(json.dumps(stats['variants'], indent=1), flush=True)
    del tr_obj, tr_sky, top_all, top_empty

    # 3. driver view, 40 held-out frames: non-sky pixels and all supervised pixels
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

    # 4. diag_topdown places: orbit 30/60/90 deg (12 m around a road point 10 m ahead) + bird's-eye 40 m up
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
        for e in (30, 60, 90):
            er = math.radians(e)
            Cc = T - 12.0 * math.cos(er) * f + 12.0 * math.sin(er) * up
            cams.append((f'{e} deg', look(Cc, T - Cc, right)))
        mb = look(T + 40.0 * up, -up, right)
        cams.append(('bird\'s-eye 40 m', mb))
        rows = []
        with torch.no_grad():
            cimg, calpha, _ = rend(cl_te, mb, K2, w2, h2, 0, bg, aa)
            _, ca2, _ = rend(cl_tr, mb, K2, w2, h2, 0, bg, aa)
            dense = calpha > 0.95
            none_ = (ca2 < 0.02) & (calpha < 0.02)
            for name, model in variants:
                row = []
                for cn, cc in cams:
                    img, al_, _ = rend(model, cc, K2, w2, h2, sh, bg, aa)
                    row.append(label(to8(img), f'{name}  {cn}'))
                agree[name].append(float(-10 * torch.log10(((img[..., :3].clamp(0, 1) - cimg[..., :3].clamp(0, 1)) ** 2)[dense].mean())))
                empty_alpha[name].append(float(al_[none_].mean()) if none_.any() else 0.0)
                rows.append(np.concatenate(row, 1))
            crow = [label(to8(rend(cl_te, cc, K2, w2, h2, 0, bg, aa)[0]), f'held-out-frame cloud  {cn}') for cn, cc in cams]
            rows.append(np.concatenate(crow, 1))
        cv2.imwrite(str(out / f'orbit_{li}_frame{i:05d}.jpg'), np.concatenate(rows, 0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    stats['birdseye_psnr_vs_testcloud'] = {k_: float(np.mean(v)) for k_, v in agree.items()}
    stats['birdseye_alpha_where_no_cloud'] = {k_: float(np.mean(v)) for k_, v in empty_alpha.items()}
    stats['seconds'] = time.time() - t_all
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
    fig.suptitle(f'{run.name}: sky painters (Gaussians that mostly cover sky pixels in training) vs aerial clean-up')
    fig.tight_layout()
    fig.savefig(out / 'stats.png', dpi=110)
    print('->', out, flush=True)


if __name__ == '__main__':
    main()
