#!/usr/bin/env python3
"""Aerial clean-up of a finished run: drop the Gaussians that matter to unsupervised aerial pixels far more than to
the images they were trained on, and save the result as a new run (the source run is not touched).

Why (diag/diag_aerial_prune.py on track01_full_2611280146, GS9e): half of what the aerial pseudo views of the
GS8/GS9 loss see lies on pixels where the fused LoGeR cloud is empty (behind building walls, never-seen ground), which
that loss never supervises. The top half of that is ~1000 Gaussians, ~2 m large and nearly opaque, that hardly show in
any training image: streaks and blobs from above. Removing Gaussians with top_empty / tr > 10 cost 0.02 dB driver-view
PSNR and lowered the bird's-eye alpha over cloud-empty places from 0.73 to 0.56.

  tr        mean blending weight per training frame (every `--step`-th training frame, half resolution)
  top_empty mean blending weight per aerial pseudo view (the GS8/GS9 sampler, 1/4 resolution), only over pixels where
            the fused cloud of the training frames is empty (alpha < 0.02)
  drop      top_empty > `--ratio` * tr

The new run goes through gsplat_scene.py --render-only (held-out metrics, route / novel-view videos) like a merge.

  docker/run.sh python3 scripts/gsplat_aerial_prune.py outputs/run/<run> [--ratio 10]
"""
import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsplat_scene as G  # noqa: E402
from create_run import create_run  # noqa: E402

ROOT = G.GS_ROOT
dev = torch.device('cuda')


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
    ap.add_argument('--ratio', type=float, default=10.0)
    ap.add_argument('--step', type=int, default=4, help='training frames: every step-th')
    ap.add_argument('--views-per-frame', type=float, default=0.3, help='aerial pseudo views per frame of the track')
    a = ap.parse_args()
    t_all = time.time()
    src = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    ti_src = json.load(open(src / 'test_info.json'))
    assert ti_src['status'] == 'success' and not ti_src['parameters']['params'].get('frames'), 'needs a full-track run'
    ck = torch.load(src / 'ckpt.pt', map_location=dev, weights_only=False)
    track = ck['track']
    p = {**G.PARAMS, **G.TRACKS[track].get('params', {}), **ck['params']}
    sp = {k: v.detach() for k, v in ck['splats'].items()}
    aa, bg = p.get('antialiased', False), ck['bg']
    prm = ti_src['parameters']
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
    train_ids = np.nonzero(np.arange(n) % p['test_every'])[0]
    N = len(sp['means'])
    print(f'{src.name}: track {track}, {N:,} Gaussians, {n} frames', flush=True)

    # masks exactly as in training (undistortion border, hood, sky)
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
    t_tr = time.time() - t0
    print(f'training contribution: {len(fr)} frames ({t_tr:.0f} s)', flush=True)

    # 2. aerial pseudo views (GS8/GS9 sampler), contribution over the cloud-empty pixels
    t0 = time.time()
    cx, crgb, _, _ = G.fused_cloud(plys, train_ids[::p['topdown_step']], c2w, K, cam, mask, p, sky_of,
                                   p['topdown_voxel'], p['topdown_min_frames'])
    ups, fwds, rights = G.route_frames(c2w)
    hcam = G.road_height(cx, c2w, ups, fwds)
    cl = G.cloud_splats(cx, crgb, p['topdown_voxel'], dev)
    del cx, crgb
    st_ = max(1, int(round(1 / p['topdown_scale'])))
    wt, ht = W // st_, H // st_
    Kt = torch.tensor(K, dtype=torch.float32, device=dev)
    Kt[:2] /= st_
    rng = np.random.default_rng(p['seed'] + 11)
    views = int(round(a.views_per_frame * n))
    top_empty = torch.zeros(N, device=dev)
    for _ in range(views):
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
            _, ca, _ = G.render(cl, vm, Kt, wt, ht, 0, bg)
        top_empty += contribution(sp, vm, Kt, wt, ht, aa, (ca[..., 0] < 0.02).float())
    top_empty /= views
    t_top = time.time() - t0
    print(f'aerial contribution: {views} views ({t_top:.0f} s)', flush=True)

    drop = (top_empty > a.ratio * tr) & (top_empty > 0)
    keep = ~drop
    st = dict(ratio=a.ratio, training_frames=len(fr), aerial_views=views, camera_height_m=hcam, dropped=int(drop.sum()),
              dropped_aerial_empty_mass=float(top_empty[drop].sum() / top_empty.sum()),
              dropped_training_mass=float(tr[drop].sum() / tr.sum()),
              dropped_scale_max_median_m=float(torch.exp(sp['scales'][drop]).max(1).values.median()) if drop.any() else None)
    print('prune:', json.dumps(st), flush=True)
    pruned = {k: v[keep].cpu() for k, v in sp.items()}
    del sp, cl, tr, top_empty

    out = create_run('full', track, root=ROOT)
    torch.save(dict(ck, splats=pruned, expo=ck['expo'].cpu(), bg=ck['bg'].cpu(), aerial_pruned_from=src.name), out / 'ckpt.pt')
    del ck
    torch.cuda.empty_cache()
    t0 = time.time()
    subprocess.run([sys.executable, str(ROOT / 'scripts' / 'gsplat_scene.py'), '--render-only', str(out)], check=True)
    t_render = time.time() - t0
    t0 = time.time()
    G.save_ply({k: torch.nn.Parameter(v) for k, v in pruned.items()}, out / 'splats.ply')
    t_ply = time.time() - t0
    rows = list(csv.DictReader(open(out / 'metrics_test.csv')))
    metrics = {k: float(np.mean([float(x[k]) for x in rows])) for k in rows[0] if k not in ('idx', 'timestamp')}
    ti = json.load(open(out / 'test_info.json'))
    ti.update(status='success', experiment=ti_src['experiment'] + '_aerialprune', version='gsplat_aerial_prune-1',
              seed=ti_src['seed'], frame_count=ti_src['frame_count'], parameters=prm,
              input_sha256=ti_src['input_sha256'], inputs_manifest=ti_src.get('inputs_manifest'),
              aerial_prune=dict(source_run=src.name, rule='drop if top_empty > ratio * tr (see script docstring)', **st),
              timings_seconds=dict(training_contribution=t_tr, aerial_contribution=t_top, render_only=t_render,
                                   save_ply=t_ply, total=time.time() - t_all),
              summary=dict(test_metrics=metrics, source_test_metrics=ti_src['summary']['test_metrics'],
                           n_gaussians=int(keep.sum()), gsplat_version=__import__('gsplat').__version__, torch=torch.__version__),
              command=' '.join(sys.argv),
              note=f'Scene reconstruction only (not a submission). {src.name} with {st["dropped"]} Gaussians removed '
                   f'that mostly cover cloud-empty aerial pixels; nothing retrained.')
    (out / 'test_info.json').write_text(json.dumps(ti, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('aerial-pruned run:', out, json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
