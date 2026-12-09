#!/usr/bin/env python3
"""Read-only charts for a gsplat_scene.py run (writes only into <run>/analysis/).

  01_training          : loss, training-view PSNR and number of Gaussians per step
  02_test_route        : PSNR / SSIM / LPIPS of every held-out frame along the route (+ histograms)
  03_topview_psnr      : top view of the trajectory, held-out frames coloured by PSNR
  04_best_median_worst : GT | render | |error| for the best, median and worst held-out frames
  05_depth_examples    : rendered RGB and expected depth for four held-out frames
  manifest.json, README.md

  docker/run.sh python3 scripts/gsplat_analysis.py outputs/run/<run>      (in midterm02/gaussian_splatting/)
"""
import csv
import hashlib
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


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(p):
    return list(csv.DictReader(open(p)))


def save(fig, out, name):
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{name}.{ext}', dpi=120)
    plt.close(fig)


def main():
    run = Path(sys.argv[1])
    run = run if run.is_absolute() else ROOT / run
    out = run / 'analysis'
    out.mkdir(exist_ok=True)
    ti = json.load(open(run / 'test_info.json'))
    prm = ti['parameters']
    cfg = prm['track']
    track = ti['track']
    src, ti_src = run, ti
    while not (src / 'train_log.csv').exists():   # post-processed run (aerial prune, route crop, novel prune): the source's logs
        post = ti_src.get('novel_prune') or ti_src.get('route_crop') or ti_src.get('aerial_prune')
        if not post:
            break
        src = run.parent / post['source_run']
        ti_src = json.load(open(src / 'test_info.json'))
    merged = 'merge' in ti_src and not (src / 'train_log.csv').exists()  # gsplat_merge.py run: per-segment logs
    logs = ([(f'part {k} ({m["core_frames"]} core frames)', rows(src.parent / m['run'] / 'train_log.csv'))
             for k, m in enumerate(ti_src['merge']['segments'])]
            if merged else [('', rows(src / 'train_log.csv'))])
    mt = rows(run / 'metrics_test.csv')
    met = ti['summary']['test_metrics']

    # 01 training curves (one line per segment for a merged run)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    k = 20
    for lab, tl in logs:
        st = np.array([int(r['step']) for r in tl])
        ps = np.array([float(r['psnr']) for r in tl])
        ax[0].plot(st, [float(r['loss']) for r in tl], lw=0.6, label=lab or None)
        if not merged:
            ax[1].plot(st, ps, lw=0.4, alpha=0.4, label='per logged step')
        ax[1].plot(st[k - 1:], np.convolve(ps, np.ones(k) / k, 'valid'), lw=1.2 if merged else 1.5,
                   label=lab or f'running mean ({k})')
        ax[2].plot(st, [int(r['n_gauss']) / 1e6 for r in tl], label=lab or None)
    ax[0].set_yscale('log')
    ax[0].set_title('training loss (L1 + D-SSIM + reg.)')
    ax[1].axhline(met['psnr_nb'], color='r', ls='--', lw=1, label=f'held-out mean {met["psnr_nb"]:.2f} dB')
    ax[1].set_title('training-view PSNR [dB] (masked)' + (f', running mean of {k}' if merged else ''))
    ax[1].legend(fontsize=7)
    ax[2].set_title('number of Gaussians [million]' + (' per segment (before the merge)' if merged else ''))
    for a in ax:
        a.set_xlabel('step')
        a.grid(alpha=0.3)
    save(fig, out, '01_training')

    # 02 held-out metrics along the route
    idx = np.array([int(r['idx']) for r in mt])
    fig, ax = plt.subplots(3, 2, figsize=(16, 9), gridspec_kw=dict(width_ratios=[4, 1]))
    for row, (key, lab) in enumerate((('psnr', 'PSNR [dB]'), ('ssim', 'SSIM'), ('lpips', 'LPIPS (alex)'))):
        if f'{key}_nb' not in mt[0]:
            continue
        v = np.array([float(r[f'{key}_nb']) for r in mt])
        vi = np.array([float(r[f'{key}_id']) for r in mt])
        ax[row, 0].plot(idx, v, '.-', ms=3, lw=0.6, label='exposure from neighbours')
        ax[row, 0].plot(idx, vi, '.', ms=2, alpha=0.5, label='identity exposure')
        ax[row, 0].set_ylabel(lab)
        ax[row, 0].grid(alpha=0.3)
        ax[row, 1].hist(v, 30, orientation='horizontal')
        ax[row, 1].axhline(v.mean(), color='r', lw=1)
        ax[row, 1].set_title(f'mean {v.mean():.3f}', fontsize=9)
    ax[0, 0].legend(fontsize=8)
    ax[2, 0].set_xlabel('frame index (held-out = every 8th)')
    fig.suptitle(f'Track{track}: held-out frames ({len(mt)})')
    save(fig, out, '02_test_route')

    # 03 top view coloured by PSNR
    ts, c2w = G.read_result(G.resolve(cfg['poses']))
    sel = prm['params'].get('frames') or (list(range(*prm['params']['segment'])) if prm['params'].get('segment') else None)
    if sel:                                        # block / segment runs train only these global frames
        ts, c2w = [ts[i] for i in sel], c2w[sel]
    P = c2w[:, :3, 3] * prm['pose_scale_to_metres']
    Pc = P - P.mean(0)
    ax3 = np.linalg.svd(Pc, full_matrices=False)[2]
    xy = Pc @ ax3[:2].T
    v = np.array([float(r['psnr_nb']) for r in mt])
    fig, a = plt.subplots(figsize=(10, 8))
    a.plot(xy[:, 0], xy[:, 1], color='#bbbbbb', lw=1, zorder=1)
    sc = a.scatter(xy[idx, 0], xy[idx, 1], c=v, cmap='viridis', s=18, zorder=2)
    a.plot(*xy[0], 'k^', ms=9, label='start')
    plt.colorbar(sc, label='held-out PSNR [dB]')
    a.set_aspect('equal')
    a.set_xlabel('LoGeR metres (trajectory plane; official route lengths are ~1.3x (T1) / ~1.6x (T2) longer)')
    a.legend()
    a.set_title(f'Track{track}: held-out PSNR along the route (route {np.linalg.norm(np.diff(P, axis=0), axis=1).sum():.0f} m)')
    save(fig, out, '03_topview_psnr')

    # 04 / 05 need renders: rebuild the scene from ckpt.pt
    dev = torch.device('cuda')
    ck = torch.load(run / 'ckpt.pt', map_location=dev)
    splats = {k_: v_ for k_, v_ in ck['splats'].items()}
    cal = prm['calibration']
    K = np.array([[cal['fx'], 0, cal['cx']], [0, cal['fy'], cal['cy']], [0, 0, 1]], np.float64)
    w, h = prm['image_size']
    maps = cv2.initUndistortRectifyMap(K, np.array([cal['k1'], cal['k2'], 0, 0, 0.]), None, K, (w, h), cv2.CV_32FC1)
    mask = cv2.imread(str(out / 'mask.png'), cv2.IMREAD_GRAYSCALE) > 127
    Kt = torch.tensor(K, dtype=torch.float32, device=dev)
    c2w_m = c2w.copy()
    c2w_m[:, :3, 3] *= prm['pose_scale_to_metres']
    sh = ck['params']['sh_degree']
    order = np.argsort(v)
    pick = [('worst', order[0]), ('worst #2', order[1]), ('median', order[len(order) // 2]), ('best', order[-1])]
    train_sorted = np.array(sorted(set(range(len(ts))) - set(idx.tolist())))
    data = G.M2 / cfg['data']

    def rend(i, mode='RGB'):
        j = np.searchsorted(train_sorted, i)
        e = ck['expo'][[train_sorted[max(j - 1, 0)], train_sorted[min(j, len(train_sorted) - 1)]]].mean(0)
        vm = torch.linalg.inv(torch.tensor(c2w_m[i], dtype=torch.float32, device=dev))
        with torch.no_grad():
            r, _, _ = G.render(splats, vm, Kt, w, h, sh, ck['bg'], mode=mode, aa=ck['params'].get('antialiased', False))
        rgb = G.apply_expo(r[..., :3], e).clamp(0, 1).cpu().numpy()
        return rgb, (r[..., 3].cpu().numpy() if mode != 'RGB' else None)

    fig, ax = plt.subplots(len(pick), 3, figsize=(18, 3.2 * len(pick)))
    for row, (lab, k_) in enumerate(pick):
        i = int(idx[k_])
        gt = cv2.cvtColor(cv2.remap(cv2.imread(str(data / 'images' / f'{ts[i]}.jpg')), maps[0], maps[1], cv2.INTER_LINEAR),
                          cv2.COLOR_BGR2RGB) / 255.
        rgb, _ = rend(i)
        err = np.abs(rgb - gt).mean(-1) * mask
        for c, (im, t) in enumerate(((gt, f'GT frame {i}'), (rgb, f'render ({lab}, PSNR {v[k_]:.2f} dB)'), (err, '|error|'))):
            ax[row, c].imshow(im, vmin=0, vmax=0.25 if c == 2 else 1, cmap='inferno' if c == 2 else None)
            ax[row, c].set_title(t, fontsize=10)
            ax[row, c].axis('off')
    save(fig, out, '04_best_median_worst')

    fig, ax = plt.subplots(4, 2, figsize=(14, 12))
    for row, k_ in enumerate(np.linspace(0, len(idx) - 1, 4).astype(int)):
        i = int(idx[k_])
        rgb, dep = rend(i, 'RGB+ED')
        ax[row, 0].imshow(rgb)
        ax[row, 0].set_title(f'held-out frame {i}: render', fontsize=10)
        im = ax[row, 1].imshow(np.where(mask, dep, np.nan), cmap='turbo_r', vmin=0, vmax=40)
        ax[row, 1].set_title('expected depth [LoGeR m] (0-40)', fontsize=10)
        plt.colorbar(im, ax=ax[row, 1], fraction=0.03)
        for a in ax[row]:
            a.axis('off')
    save(fig, out, '05_depth_examples')

    man = dict(run=run.name, script='scripts/gsplat_analysis.py', script_sha256=sha(ROOT / 'scripts/gsplat_analysis.py'),
               inputs_sha256={f: sha(run / f) for f in ('train_log.csv', 'metrics_test.csv', 'test_info.json', 'ckpt.pt')
                              if (run / f).exists()}
               | {cfg['poses']: sha(G.resolve(cfg['poses']))})
    json.dump(man, open(out / 'manifest.json', 'w'), indent=2)
    (out / 'README.md').write_text(f'''# 圖表說明（Gaussian splatting 場景重建，Track{track}）

用最佳 run（`{cfg["poses"]}`）的 pose（固定、不再優化）訓練 3D Gaussian splatting；每 8 幀留 1 幀當 held-out，從頭到尾沒有用來訓練。
held-out 平均：PSNR {met["psnr_nb"]:.2f} dB、SSIM {met["ssim_nb"]:.3f}、LPIPS {met.get("lpips_nb", float("nan")):.3f}（遮掉引擎蓋與去畸變後的無效邊緣）。

- `01_training`：訓練損失、訓練視角 PSNR、高斯數量（MCMC 上限 {ck["params"]["cap_max"]:,}）。
- `02_test_route`：每個 held-out 幀的 PSNR／SSIM／LPIPS 沿路線；「exposure from neighbours」用前後兩個訓練幀的曝光參數，「identity」不做曝光補償。
- `03_topview_psnr`：軌跡俯視圖（換算成約公尺），held-out 幀依 PSNR 上色；低的地方可能是 pose 較差、動態物體或少見的視角。
- `04_best_median_worst`：最差兩張、中位數、最好的 held-out 幀：原圖｜渲染｜誤差。
- `05_depth_examples`：渲染的 RGB 與期望深度（公尺，依 pose 尺度換算）。
- `mask.png`：計算損失與指標用的有效像素（白）；引擎蓋與去畸變後的黑角是黑色。

圖表只讀 run 的輸出，不改任何結果；這是場景重建，不是提交，也沒有 ground truth。
''', encoding='utf-8')
    print('analysis written to', out)


if __name__ == '__main__':
    main()
