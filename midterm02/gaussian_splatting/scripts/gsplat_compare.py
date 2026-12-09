#!/usr/bin/env python3
"""Ablation charts for several gsplat_scene.py runs of the same track (read-only; writes outputs/cache/compare/).

  <name>_metrics       : held-out PSNR / SSIM / LPIPS, sky opacity, LoGeR-depth agreement per run;
                         per held-out frame PSNR difference to the first run along the route
  <name>_novel_views   : the same novel cameras rendered by every run (raised 3 m + 1.5 m left + 20 deg down,
                         and one lane to the left), plus the driver view of a held-out frame
  <name>.json          : all numbers

Sky opacity  = mean rendered alpha on SegFormer sky pixels of held-out frames (1 = something is drawn in front of
               the sky, 0 = the learnt background shows): measures the white "ceiling" LoGeR's sky points created.
Depth agreement = median |rendered depth - LoGeR depth| / LoGeR depth on held-out frames (non-sky points); LoGeR is
               not ground truth, so this is consistency with LoGeR, not accuracy.

  docker/run.sh python3 scripts/gsplat_compare.py NAME outputs/run/<run1> outputs/run/<run2> ...
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsplat_scene as G  # noqa: E402

ROOT = G.GS_ROOT
NOVEL_FRAMES = (300, 650, 1000)


def main():
    name, runs = sys.argv[1], [Path(r) if Path(r).is_absolute() else ROOT / r for r in sys.argv[2:]]
    out = ROOT / 'outputs' / 'cache' / 'compare'
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    infos = [json.load(open(r / 'test_info.json')) for r in runs]
    labels = [f'{i.get("experiment", "?").replace("_track" + i["track"], "")}\n{r.name}' for i, r in zip(infos, runs)]
    prm = infos[0]['parameters']
    track = infos[0]['track']
    cfg = G.TRACKS[track]
    data = G.M2 / cfg['data']
    ts, c2w = G.read_result(G.resolve(prm['track']['poses']))
    sel = prm['params'].get('frames') or (list(range(*prm['params']['segment'])) if prm['params'].get('segment') else None)
    if sel:                                        # block / segment runs train only these global frames
        ts, c2w = [ts[i] for i in sel], c2w[sel]
    c2w[:, :3, 3] *= prm['pose_scale_to_metres']
    cal = prm['calibration']
    K = np.array([[cal['fx'], 0, cal['cx']], [0, cal['fy'], cal['cy']], [0, 0, 1]], np.float64)
    w, h = prm['image_size']
    cam = json.load(open(data / 'camera_info.json'))
    cam.update(k1=cal['k1'], k2=cal['k2'])
    maps = cv2.initUndistortRectifyMap(K, np.array([cal['k1'], cal['k2'], 0, 0, 0.]), None, K, (w, h), cv2.CV_32FC1)
    mask = cv2.imread(str(runs[0] / 'analysis' / 'mask.png'), cv2.IMREAD_GRAYSCALE) > 127
    sky_f = sorted((ROOT / 'outputs' / 'cache' / 'sky').glob(f'track{track}_*.npz'))[-1]
    zf = np.load(sky_f)
    n_all = len(G.read_result(G.resolve(prm['track']['poses']))[0])      # sky cache covers the whole track
    sky = np.unpackbits(zf['bits'], count=n_all * h * w).reshape(n_all, h, w).astype(bool)
    if sel:
        sky = sky[sel]
    mts = [list(csv.DictReader(open(r / 'metrics_test.csv'))) for r in runs]
    idx = np.array([int(x['idx']) for x in mts[0]])
    Kt = torch.tensor(K, dtype=torch.float32, device=dev)
    p_ref = dict(G.PARAMS, loger_undistort=True)
    kd = np.ones((5, 5), np.uint8)
    eval_ids = idx[::4]                        # every 4th held-out frame for sky / depth (speed)
    loger = {}
    for i in eval_ids:
        ui, vi, z, _, _ = G.loger_frame(data / 'raw_ply' / f'{ts[i]}.ply', K, cam, p_ref, mask, cv2.dilate(sky[i].astype(np.uint8), kd) > 0)
        loger[i] = (torch.from_numpy(vi).to(dev), torch.from_numpy(ui).to(dev), torch.from_numpy(z).to(dev))
    res, novel = [], []
    th = np.radians(20)
    Rp = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
    for r, info, mt in zip(runs, infos, mts):
        ck = torch.load(r / 'ckpt.pt', map_location=dev)
        sp, sh, bg = ck['splats'], ck['params']['sh_degree'], ck['bg']
        aa = ck['params'].get('antialiased', False)
        sky_a, drel = [], []
        with torch.no_grad():
            for i in eval_ids:
                vm = torch.linalg.inv(torch.tensor(c2w[i], dtype=torch.float32, device=dev))
                o, a, _ = G.render(sp, vm, Kt, w, h, sh, bg, mode='RGB+ED', aa=aa)
                s_ = torch.from_numpy(sky[i] & mask).to(dev)
                if s_.any():
                    sky_a.append(float(a[..., 0][s_].mean()))
                vi, ui, z = loger[i]
                drel.append(float(((o[..., 3][vi, ui] - z).abs() / z).median()))
            views = []
            for i in NOVEL_FRAMES:
                row = []
                for kind in ('driver', 'raised', 'lane_left'):
                    m = c2w[i].copy()
                    if kind == 'raised':
                        m[:3, 3] = m[:3, 3] + m[:3, :3] @ np.array([-1.5, -3.0, 0.0])
                        m[:3, :3] = m[:3, :3] @ Rp.T
                    elif kind == 'lane_left':
                        m[:3, 3] = m[:3, 3] + m[:3, :3] @ np.array([-1.5, 0.0, 0.0])
                    o, _, _ = G.render(sp, torch.linalg.inv(torch.tensor(m, dtype=torch.float32, device=dev)), Kt * 0.5 + torch.tensor([[0, 0, 0], [0, 0, 0], [0, 0, 0.5]], device=dev),
                                       w // 2, h // 2, sh, bg, aa=aa)
                    row.append(o.clamp(0, 1).cpu().numpy())
                views.append(row)
        novel.append(views)
        res.append(dict(run=r.name, experiment=info.get('experiment'), n_gaussians=info['summary']['n_gaussians'],
                        **{k: v for k, v in info['summary']['test_metrics'].items()},
                        sky_alpha_heldout=float(np.mean(sky_a)) if sky_a else None,
                        depth_rel_median_heldout=float(np.median(drel)),
                        psnr_per_frame=[float(x['psnr_nb']) for x in mt]))
        del ck, sp
        torch.cuda.empty_cache()

    # metrics figure
    fig = plt.figure(figsize=(17, 9))
    gs = fig.add_gridspec(2, 5)
    keys = [('psnr_nb', 'PSNR [dB] (higher better)'), ('ssim_nb', 'SSIM (higher)'), ('lpips_nb', 'LPIPS (lower)'),
            ('sky_alpha_heldout', 'sky opacity (lower = no ceiling)'), ('depth_rel_median_heldout', 'median |D - LoGeR| / LoGeR')]
    colors = plt.cm.tab10(np.arange(len(runs)))
    for k, (key, lab) in enumerate(keys):
        a = fig.add_subplot(gs[0, k])
        v = [x[key] if x[key] is not None else np.nan for x in res]
        a.bar(range(len(res)), v, color=colors)
        for j, vv in enumerate(v):
            a.text(j, vv, f'{vv:.3f}', ha='center', va='bottom', fontsize=9)
        a.set_xticks(range(len(res)), [lb.split('\n')[0] for lb in labels], rotation=20, fontsize=8)
        a.set_title(lab, fontsize=10)
        if key.startswith(('psnr', 'ssim')):
            lo = min(v) - (max(v) - min(v) + 1e-3) * 2
            a.set_ylim(lo, max(v) + (max(v) - min(v) + 1e-3) * 0.8)
    a = fig.add_subplot(gs[1, :])
    base = np.array(res[0]['psnr_per_frame'])
    for j, x in enumerate(res[1:], 1):
        d = np.array(x['psnr_per_frame']) - base
        a.plot(idx, d, '.-', ms=3, lw=0.6, color=colors[j], label=f'{labels[j].split(chr(10))[0]} - {labels[0].split(chr(10))[0]}: mean {d.mean():+.2f} dB')
    a.axhline(0, color='k', lw=0.5)
    a.set_xlabel('held-out frame')
    a.set_ylabel('PSNR difference [dB]')
    a.legend(fontsize=9)
    a.grid(alpha=0.3)
    fig.suptitle(f'Track{track} Gaussian splatting ablation ({", ".join(r.name for r in runs)})')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{name}_metrics.{ext}', dpi=110)
    plt.close(fig)

    # novel views figure: rows = frame x view kind, columns = runs
    kinds = ('driver (frame %d)', 'raised 3 m, 1.5 m left, 20 deg down', 'one lane left (1.5 m)')
    fig, ax = plt.subplots(len(NOVEL_FRAMES) * 3, len(runs), figsize=(5.2 * len(runs), 3.5 * 3 * len(NOVEL_FRAMES)))
    ax = np.atleast_2d(ax)
    for c in range(len(runs)):
        for fi, i in enumerate(NOVEL_FRAMES):
            for k in range(3):
                a = ax[fi * 3 + k, c]
                a.imshow(novel[c][fi][k])
                a.axis('off')
                a.set_title((labels[c].split('\n')[0] + ': ' if fi == 0 and k == 0 else '') + (kinds[k] % i if k == 0 else kinds[k]), fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f'{name}_novel_views.png', dpi=80)
    fig.savefig(out / f'{name}_novel_views.pdf', dpi=80)
    plt.close(fig)
    for x in res:
        x.pop('psnr_per_frame')
    json.dump(dict(runs=res, sky_cache=sky_f.name, eval_frames=[int(i) for i in eval_ids], novel_frames=NOVEL_FRAMES),
              open(out / f'{name}.json', 'w'), indent=2)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
