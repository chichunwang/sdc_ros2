#!/usr/bin/env python3
"""Join block runs (gsplat_scene.py --block K) or segment runs (--segment K) into one scene; evaluate it on the route.

Why: one 3DGS model over the 1.3 km Track2 route runs away (Gaussians are mostly seen from > 100 m, see README), while
a ~190 m piece trains like Track1. Track2 also drives every street twice in opposite directions, so the pieces are
spatial blocks (k-means of the camera centres, both passes; VastGaussian-style), not time segments.

Ownership: each Gaussian is assigned to its nearest camera centre (any frame of the track) and kept only by the run
whose core contains that frame: block runs -> the frame's k-means label; segment runs -> core [b_k, b_k+1) with the
boundaries in the middle of the overlaps. Exposure of frame i comes from the run whose core contains i; the
background colour is the mean. The merged run then goes through gsplat_scene.py --render-only (held-out metrics on
every 8th frame of the whole track, route / novel-view videos), and its test_info.json is written here.

  docker/run.sh python3 scripts/gsplat_merge.py outputs/run/<run0> ... outputs/run/<runK>
"""
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsplat_scene as G  # noqa: E402
from create_run import create_run  # noqa: E402

ROOT = G.GS_ROOT


def main():
    t_all = time.time()
    runs = [Path(r) if Path(r).is_absolute() else ROOT / r for r in sys.argv[1:]]
    infos = [json.load(open(r / 'test_info.json')) for r in runs]
    for r, i in zip(runs, infos):
        assert i['status'] == 'success' and i['parameters']['params'].get('frames'), f'{r.name}: not a finished block/segment run'
    track = infos[0]['track']
    prm0 = infos[0]['parameters']
    ts_all, c2w = G.read_result(G.resolve(prm0['track']['poses']))
    n_all = len(ts_all)
    scales = [i['parameters']['pose_scale_to_metres'] for i in infos]
    assert max(scales) - min(scales) < 1e-9, scales
    cams = c2w[:, :3, 3] * scales[0]
    frames = [np.array(i['parameters']['params']['frames']) for i in infos]
    owner = np.full(n_all, -1)                                      # run index whose core contains each frame
    if all(i['parameters']['params'].get('block') for i in infos):
        b = infos[0]['parameters']['params']['block']
        label, _ = G.spatial_blocks(cams, b['k'], b['margin'], b['seed'])
        idx = [i['parameters']['params']['block']['index'] for i in infos]
        assert sorted(idx) == list(range(b['k'])), f'need every block once, got {idx}'
        for k, j in enumerate(idx):
            owner[label == j] = k
        kind = 'blocks'
    else:
        order = np.argsort([f[0] for f in frames])
        runs, infos, frames = [runs[k] for k in order], [infos[k] for k in order], [frames[k] for k in order]
        segs = [(int(f[0]), int(f[-1]) + 1) for f in frames]
        assert segs[0][0] == 0 and segs[-1][1] == n_all, segs
        for (a0, a1), (b0, b1) in zip(segs[:-1], segs[1:]):
            assert b0 < a1, f'segments {a0}-{a1} and {b0}-{b1} do not overlap'
        bounds = [0] + [(b0 + a1) // 2 for (_, a1), (b0, _) in zip(segs[:-1], segs[1:])] + [n_all]
        for k, (c0, c1) in enumerate(zip(bounds[:-1], bounds[1:])):
            owner[c0:c1] = k
        kind = 'segments'
    assert (owner >= 0).all()
    for k, f in enumerate(frames):
        assert np.isin(np.nonzero(owner == k)[0], f).all(), f'{runs[k].name}: core frames outside its training frames'
    tree = cKDTree(cams)

    merged = {}
    expo = torch.zeros(n_all, 6)
    bgs, kept = [], []
    for k, (r, f) in enumerate(zip(runs, frames)):
        ck = torch.load(r / 'ckpt.pt', map_location='cpu', weights_only=False)
        sp = ck['splats']
        _, near = tree.query(sp['means'].numpy().astype(np.float64), workers=-1)
        keep = torch.from_numpy(owner[near] == k)
        for key, v in sp.items():
            merged.setdefault(key, []).append(v[keep])
        core = np.nonzero(owner == k)[0]
        expo[core] = ck['expo'][np.searchsorted(f, core)]          # f is sorted: local row of each core frame
        bgs.append(ck['bg'])
        kept.append(dict(run=r.name, frames=int(len(f)), core_frames=int(len(core)), n_gaussians=int(len(keep)),
                         kept=int(keep.sum())))
        print(f'{r.name}: {len(f)} frames, core {len(core)}: keep {int(keep.sum())} / {len(keep)} Gaussians', flush=True)
        del ck, sp
    merged = {k: torch.cat(v) for k, v in merged.items()}
    n_g = len(merged['means'])
    params = dict(infos[0]['parameters']['params'])
    for key in ('segment_index', 'frames', 'block'):
        params.pop(key, None)
    params['segment'] = None
    out = create_run('full', track, root=ROOT)
    torch.save(dict(track=track, params=params, splats=merged, expo=expo, bg=torch.stack(bgs).mean(0), scale=scales[0],
                    merged_from=[r.name for r in runs]), out / 'ckpt.pt')
    t_merge = time.time() - t_all
    print(f'merged {n_g} Gaussians -> {out}', flush=True)

    # held-out metrics + videos of the whole route through the normal render path
    t0 = time.time()
    subprocess.run([sys.executable, str(ROOT / 'scripts' / 'gsplat_scene.py'), '--render-only', str(out)], check=True)
    t_render = time.time() - t0
    t0 = time.time()
    G.save_ply({k: torch.nn.Parameter(v) for k, v in merged.items()}, out / 'splats.ply')
    t_ply = time.time() - t0
    rows = list(csv.DictReader(open(out / 'metrics_test.csv')))
    metrics = {k: float(np.mean([float(x[k]) for x in rows])) for k in rows[0] if k not in ('idx', 'timestamp')}
    ti = json.load(open(out / 'test_info.json'))
    parameters = dict(prm0, params=params, n_train=int(sum(1 for i in range(n_all) if i % params['test_every'])),
                      n_test=len(rows))
    ti.update(status='success', experiment=re.sub(r'_(seg|block)\d+$', '', infos[0]['experiment']) + '_merged', version='gsplat_merge-1',
              seed=params['seed'], frame_count=n_all, parameters=parameters,
              input_sha256=infos[0]['input_sha256'], inputs_manifest=infos[0].get('inputs_manifest'),
              merge=dict(kind=kind, segments=kept, rule='nearest camera centre -> the run whose core contains that frame '
                                                        '(blocks: k-means label; segments: middle of the overlaps); exposure '
                                                        'from the core run; background = mean'),
              timings_seconds=dict(merge=t_merge, render_only=t_render, save_ply=t_ply, total=time.time() - t_all),
              summary=dict(test_metrics=metrics, n_gaussians=n_g, gsplat_version=__import__('gsplat').__version__,
                           torch=torch.__version__),
              command=' '.join(sys.argv),
              note=f'Scene reconstruction only (not a submission). Joined from {len(runs)} {kind}; poses fixed to the '
                   'best run; held-out frames (every 8th of the track) were never trained on by any of them.')
    (out / 'test_info.json').write_text(json.dumps(ti, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('merged run:', out, json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
