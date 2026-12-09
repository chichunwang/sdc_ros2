#!/usr/bin/env python3
"""Novel-view clean-up of a finished run: drop the Gaussians that are hidden behind other Gaussians in every training
image but paint the views a viewer looks from (oblique / from above, around the route), and save the result as a new
run (the source run is not touched). The user asked on 2026-11-28 to remove the dark leaf-like streaks that remain
around the roadside trees after the route crop.

Why (diag/diag_streak_attrib.py, diag/diag_novel_prune.py on the 30 m route-crop runs):
  - the streaks are not depth needles (long along the training ray; squashing those, diag/diag_needles.py, changes
    nothing visible);
  - a starburst fan on Track1 is 43 Gaussians, median 2.2 m and nearly opaque; the big blurred blades and the purple
    blob on Track2 are ~1200 Gaussians of 1.5 m / 9 Gaussians of 4.5 m. All of them are elongated or flat across
    the training rays but almost entirely hidden in every training image (median exposure 0.01-0.05, against 0.44-0.47 for
    the training weight as a whole), so the photometric loss never shaped them;
  - gsplat_aerial_prune.py only looked at aerial pixels where the fused cloud is empty, so it kept them.
The small dark leaves on the tree crowns are NOT hidden (exposure ~0.28): they are the trees as the car saw them from
the side, and no pruning removes them without removing the trees from the driver view.

  tr        mean blending weight per training frame (every `--step`-th training frame, half resolution)
  exposure  largest blending weight / unoccluded footprint over the training frames (train_contribution)
  novel     mean blending weight per novel view (all pixels, 1/4 resolution). Views: a road point near a random
            training camera (ahead / lateral offsets), random yaw, elevation 15-90 deg, distance 8-60 m (VIEWS)
  drop      exposure < `--exposure` and novel > `--ratio` * tr

  docker/run.sh python3 scripts/gsplat_novel_prune.py outputs/run/<run> [--exposure 0.05] [--ratio 1]
"""
import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsplat_scene as G  # noqa: E402
from create_run import create_run  # noqa: E402
from gsplat_route_crop import camera_height  # noqa: E402

ROOT = G.GS_ROOT
dev = torch.device('cuda')
VIEWS = dict(elev=(15.0, 90.0), dist=(8.0, 60.0), ahead=(-20.0, 35.0), lateral=35.0, per_frame=0.3, scale=0.25)


def contribution(sp, vm, K, w, h, aa, footprint=False):
    """sum_px T_i alpha_i over the image for every Gaussian; vm = world-to-camera. footprint: also the unoccluded
    footprint opacity * 2 pi sqrt(det of the projected 2-D covariance) (0 where the Gaussian is not projected)."""
    from gsplat import rasterization
    col = torch.zeros(len(sp['means']), 1, device=dev, requires_grad=True)
    out, _, info = rasterization(
        means=sp['means'], quats=sp['quats'], scales=torch.exp(sp['scales']),
        opacities=torch.sigmoid(sp['opacities']), colors=col, viewmats=vm[None], Ks=K[None], width=w,
        height=h, packed=False, rasterize_mode='antialiased' if aa else 'classic')
    out[0, ..., 0].sum().backward()
    if not footprint:
        return col.grad[:, 0]
    con, op = info['conics'][0].detach(), info['opacities'][0].detach()
    det = (con[:, 0] * con[:, 2] - con[:, 1] ** 2).clamp_min(1e-20)
    vis = (info['radii'][0] > 0).all(-1)
    return col.grad[:, 0], torch.where(vis, op * 2 * math.pi / det.sqrt(), torch.zeros_like(op))


def train_contribution(sp, c2w, ids, K, W, H, aa):
    """(tr, exposure): mean blending weight per training frame at half resolution, and the largest exposure over the
    frames = blending weight / unoccluded footprint -- ~1 when the Gaussian is fully visible in some training frame,
    ~0 when every training frame sees it only through gaps of the Gaussians in front (or not at all)."""
    Kv = torch.tensor(K, dtype=torch.float32, device=dev)
    Kv[:2] *= 0.5
    tr = torch.zeros(len(sp['means']), device=dev)
    expo = torch.zeros(len(sp['means']), device=dev)
    for i in ids:
        g, fp = contribution(sp, torch.linalg.inv(torch.tensor(c2w[i], dtype=torch.float32, device=dev)), Kv,
                             W // 2, H // 2, aa, footprint=True)
        tr += g
        expo = torch.maximum(expo, torch.where(fp > 0, g / fp.clamp_min(1e-12), torch.zeros_like(g)))
    return tr / len(ids), expo.clamp(max=1)


def novel_views(c2w, train_ids, hcam, n_views, seed, v=VIEWS):
    """c2w of random viewer-like cameras around the route (see the docstring)."""
    ups, fwds, rights = G.route_frames(c2w)
    C = c2w[:, :3, 3]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_views):
        j = int(train_ids[rng.integers(len(train_ids))])
        el = math.radians(rng.uniform(*v['elev']))
        dd = rng.uniform(*v['dist'])
        yaw = rng.uniform(0, 2 * math.pi)
        up_, f_, r_ = ups[j], fwds[j], rights[j]
        T = C[j] + rng.uniform(*v['ahead']) * f_ - hcam * up_ + rng.uniform(-v['lateral'], v['lateral']) * r_
        fy = math.cos(yaw) * f_ + math.sin(yaw) * r_
        Cc = T - dd * math.cos(el) * fy + dd * math.sin(el) * up_
        out.append(G.look_at(Cc, T, np.cross(-up_, fy)))
    return out


def novel_contribution(sp, views, K, W, H, aa, scale=VIEWS['scale']):
    """Mean blending weight per novel view at `scale` resolution."""
    st_ = max(1, int(round(1 / scale)))
    Kt = torch.tensor(K, dtype=torch.float32, device=dev)
    Kt[:2] /= st_
    nv = torch.zeros(len(sp['means']), device=dev)
    for m in views:
        nv += contribution(sp, torch.linalg.inv(torch.tensor(m, dtype=torch.float32, device=dev)), Kt, W // st_, H // st_, aa)
    return nv / len(views)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--exposure', type=float, default=0.05, help='hidden: largest training exposure below this')
    ap.add_argument('--ratio', type=float, default=1.0, help='and novel-view weight above ratio x training weight')
    ap.add_argument('--step', type=int, default=2, help='training frames: every step-th')
    a = ap.parse_args()
    t_all = time.time()
    src = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    ti_src = json.load(open(src / 'test_info.json'))
    assert ti_src['status'] == 'success' and not ti_src['parameters']['params'].get('frames'), 'needs a full-track run'
    ck = torch.load(src / 'ckpt.pt', map_location=dev, weights_only=False)
    track = ck['track']
    p = {**G.PARAMS, **G.TRACKS[track].get('params', {}), **ck['params']}
    sp = {k: v.detach() for k, v in ck['splats'].items()}
    aa = p.get('antialiased', False)
    prm = ti_src['parameters']
    data = G.M2 / prm['track']['data']
    ts, c2w = G.read_result(G.resolve(prm['track']['poses']))
    c2w = c2w.copy()
    c2w[:, :3, 3] *= prm['pose_scale_to_metres']
    n = len(ts)
    cal = prm['calibration']
    K = np.array([[cal['fx'], 0, cal['cx']], [0, cal['fy'], cal['cy']], [0, 0, 1]], np.float64)
    cam = json.load(open(data / 'camera_info.json'))
    W, H = int(cam['width']), int(cam['height'])
    train_ids = np.nonzero(np.arange(n) % p['test_every'])[0]
    N = len(sp['means'])
    hcam = camera_height(ti_src, src)
    print(f'{src.name}: track {track}, {N:,} Gaussians, {n} frames, camera {hcam:.2f} m', flush=True)

    t0 = time.time()
    fr = train_ids[::a.step]
    tr, expo = train_contribution(sp, c2w, fr, K, W, H, aa)
    t_tr = time.time() - t0
    t0 = time.time()
    views = novel_views(c2w, train_ids, hcam, int(round(VIEWS['per_frame'] * n)), p['seed'] + 23)
    nv = novel_contribution(sp, views, K, W, H, aa)
    t_nv = time.time() - t0
    print(f'contributions: {len(fr)} training frames ({t_tr:.0f} s), {len(views)} novel views ({t_nv:.0f} s)', flush=True)

    drop = (expo < a.exposure) & (nv > a.ratio * tr)
    keep = ~drop
    st = dict(exposure=a.exposure, ratio=a.ratio, training_frames=len(fr), novel_views=len(views), views=VIEWS, camera_height_m=hcam,
              dropped=int(drop.sum()), dropped_frac=float(drop.float().mean()),
              dropped_novel_mass=float(nv[drop].sum() / nv.sum()), dropped_training_mass=float(tr[drop].sum() / tr.sum()),
              dropped_scale_max_median_m=float(torch.exp(sp['scales'][drop]).max(1).values.median()) if drop.any() else None)
    print('prune:', json.dumps(st), flush=True)
    pruned = {k: v[keep].cpu() for k, v in sp.items()}
    del sp, tr, nv, expo

    out = create_run('full', track, root=ROOT)
    torch.save(dict(ck, splats=pruned, expo=ck['expo'].cpu(), bg=ck['bg'].cpu(), novel_pruned_from=src.name), out / 'ckpt.pt')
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
    ti.update(status='success', experiment=ti_src['experiment'] + '_novelprune', version='gsplat_novel_prune-1',
              seed=ti_src['seed'], frame_count=ti_src['frame_count'], parameters=prm,
              input_sha256=ti_src['input_sha256'], inputs_manifest=ti_src.get('inputs_manifest'),
              novel_prune=dict(source_run=src.name, rule='drop if exposure < exposure and novel > ratio * tr (see script docstring)', **st),
              timings_seconds=dict(training_contribution=t_tr, novel_contribution=t_nv, render_only=t_render,
                                   save_ply=t_ply, total=time.time() - t_all),
              summary=dict(test_metrics=metrics, source_test_metrics=ti_src['summary']['test_metrics'],
                           n_gaussians=int(keep.sum()), gsplat_version=__import__('gsplat').__version__, torch=torch.__version__),
              command=' '.join(sys.argv),
              note=f'Scene reconstruction only (not a submission). {src.name} with {st["dropped"]} Gaussians removed '
                   f'that are hidden in every training image but paint viewer-like novel views; nothing retrained.')
    for k in ('aerial_prune', 'merge', 'route_crop', 'source_aerial_prune', 'source_merge'):
        if k in ti_src:
            ti[k if k.startswith('source_') else f'source_{k}'] = ti_src[k]
    (out / 'test_info.json').write_text(json.dumps(ti, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('novel-pruned run:', out, json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
