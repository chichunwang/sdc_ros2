#!/usr/bin/env python3
"""Route crop of a finished run: keep only the Gaussians near the driven road and save the result as a new run (the
source run is not touched). The user asked for it on 2026-11-28: far from the road the scene is only ever seen from a
distance and at grazing angles, and in the viewer it is mostly noise (streaks, blobs, half-transparent clutter).

Per Gaussian, against the camera route (every 2nd camera centre):
  horiz   horizontal distance to the nearest camera centre (horizontal = perpendicular to that camera's route up)
  height  height above the road: (x - C_j) . up_j + camera height above the road
Keep: horiz <= --radius and -below <= height <= --above. diag/diag_route_crop.py measured the radii.

  docker/run.sh python3 scripts/gsplat_route_crop.py outputs/run/<run> [--radius 25] [--above 20] [--below 3]
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsplat_scene as G  # noqa: E402
from create_run import create_run  # noqa: E402

ROOT = G.GS_ROOT
dev = torch.device('cuda')


def route_geometry(means, c2w, hcam, step=2, chunk=200_000):
    """(horizontal distance to the route [m], height above the road [m]) for every point of means [N, 3] (cuda)."""
    ups, _, _ = G.route_frames(c2w)
    C = torch.tensor(c2w[::step, :3, 3], dtype=torch.float32, device=dev)
    U = torch.tensor(ups[::step], dtype=torch.float32, device=dev)
    horiz = torch.empty(len(means), device=dev)
    height = torch.empty(len(means), device=dev)
    for s in range(0, len(means), chunk):
        x = means[s:s + chunk]
        j = torch.cdist(x, C).argmin(1)
        d = x - C[j]
        v = (d * U[j]).sum(1)
        horiz[s:s + chunk] = (d - v[:, None] * U[j]).norm(dim=1)
        height[s:s + chunk] = v + hcam
    return horiz, height


def camera_height(ti, run):
    """Camera height above the road, from the aerial clean-up record when there is one (same fused cloud), else
    measured on the fused cloud of every 8th frame."""
    for key in ('aerial_prune', 'source_aerial_prune'):      # the latter: a run post-processed from a pruned run
        ap = ti.get(key)
        if ap and 'camera_height_m' in ap:
            return float(ap['camera_height_m'])
    raise SystemExit(f'{run.name}: no aerial_prune.camera_height_m in test_info.json; run gsplat_aerial_prune.py first')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--radius', type=float, default=25.0, help='max horizontal distance from the route [m]')
    ap.add_argument('--above', type=float, default=20.0, help='max height above the road [m]')
    ap.add_argument('--below', type=float, default=3.0, help='max depth below the road [m]')
    a = ap.parse_args()
    t_all = time.time()
    src = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    ti_src = json.load(open(src / 'test_info.json'))
    assert ti_src['status'] == 'success' and not ti_src['parameters']['params'].get('frames'), 'needs a full-track run'
    ck = torch.load(src / 'ckpt.pt', map_location=dev, weights_only=False)
    track = ck['track']
    prm = ti_src['parameters']
    ts, c2w = G.read_result(G.resolve(prm['track']['poses']))
    c2w = c2w.copy()
    c2w[:, :3, 3] *= prm['pose_scale_to_metres']
    sp = {k: v.detach() for k, v in ck['splats'].items()}
    N = len(sp['means'])
    hcam = camera_height(ti_src, src)
    print(f'{src.name}: track {track}, {N:,} Gaussians, camera {hcam:.2f} m above the road', flush=True)

    t0 = time.time()
    horiz, height = route_geometry(sp['means'], c2w, hcam)
    keep = (horiz <= a.radius) & (height >= -a.below) & (height <= a.above)
    opa = torch.sigmoid(sp['opacities'])
    st = dict(radius_m=a.radius, above_m=a.above, below_m=a.below, camera_height_m=hcam,
              dropped=int((~keep).sum()), dropped_frac=float((~keep).float().mean()),
              dropped_opacity_frac=float(opa[~keep].sum() / opa.sum()),
              dropped_by_radius=int((horiz > a.radius).sum()),
              dropped_by_height=int(((height < -a.below) | (height > a.above)).sum()), seconds=time.time() - t0)
    print('crop:', json.dumps(st), flush=True)
    cropped = {k: v[keep].cpu() for k, v in sp.items()}
    del sp, horiz, height

    out = create_run('full', track, root=ROOT)
    torch.save(dict(ck, splats=cropped, expo=ck['expo'].cpu(), bg=ck['bg'].cpu(), route_cropped_from=src.name),
               out / 'ckpt.pt')
    del ck
    torch.cuda.empty_cache()
    t0 = time.time()
    subprocess.run([sys.executable, str(ROOT / 'scripts' / 'gsplat_scene.py'), '--render-only', str(out)], check=True)
    t_render = time.time() - t0
    t0 = time.time()
    G.save_ply({k: torch.nn.Parameter(v) for k, v in cropped.items()}, out / 'splats.ply')
    t_ply = time.time() - t0
    rows = list(csv.DictReader(open(out / 'metrics_test.csv')))
    metrics = {k: float(np.mean([float(x[k]) for x in rows])) for k in rows[0] if k not in ('idx', 'timestamp')}
    ti = json.load(open(out / 'test_info.json'))
    ti.update(status='success', experiment=ti_src['experiment'] + '_routecrop', version='gsplat_route_crop-1',
              seed=ti_src['seed'], frame_count=ti_src['frame_count'], parameters=prm,
              input_sha256=ti_src['input_sha256'], inputs_manifest=ti_src.get('inputs_manifest'),
              route_crop=dict(source_run=src.name, rule='keep horiz <= radius and -below <= height <= above '
                                                        '(see script docstring)', **st),
              timings_seconds=dict(crop=st['seconds'], render_only=t_render, save_ply=t_ply, total=time.time() - t_all),
              summary=dict(test_metrics=metrics, source_test_metrics=ti_src['summary']['test_metrics'],
                           n_gaussians=int(keep.sum()), gsplat_version=__import__('gsplat').__version__,
                           torch=torch.__version__),
              command=' '.join(sys.argv),
              note=f'Scene reconstruction only (not a submission). {src.name} with the {st["dropped"]} Gaussians '
                   f'farther than {a.radius:g} m from the route (or outside -{a.below:g}..{a.above:g} m height) removed; '
                   f'nothing retrained. Held-out metrics drop where the images show things beyond the radius.')
    for k in ('aerial_prune', 'merge'):
        if k in ti_src:
            ti[f'source_{k}'] = ti_src[k]
    (out / 'test_info.json').write_text(json.dumps(ti, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('route-cropped run:', out, json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
