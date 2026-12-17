#!/usr/bin/env python3
"""Reproduce the Dev lateral-noise estimate and compare 10f, 10h and 10j.

python scripts/t1_bearing.py <10f run> <10h run> <10j run> <10f trace directory>
Analysis only. Development-box matches are approximate. No Test GT is used.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from create_run import digest  # noqa: E402
from mot.dataset import DATASETS, iter_frames  # noqa: E402
from mot.geometry import project  # noqa: E402
from mot.lift import CueBias, lift_frame  # noqa: E402
from mot.pipeline import report_lat_scale, variant  # noqa: E402
from run_track import load_inputs  # noqa: E402
from t1_compare import COLORS, INK, paired_metrics, plt, rows, save, setup  # noqa: E402

NAMES = ('10f', '10h', '10j')
GT = DATASETS['02'] / 'development/development_solution.csv'


def calibration():
    """Match a projected Dev centre inside a same-class box without using predicted depth."""
    cfg = variant('t1_10j')
    _, det, depth, _ = load_inputs(cfg, 'M02')
    gt = {r['Id']: json.loads(r['Target'])['targets'] for r in rows(GT)}
    cb = CueBias(cfg.lift)
    samples = []
    for fr in iter_frames(DATASETS['02'], 'development'):
        cal, targets = fr.calib, gt[fr.id]
        C = -cal.T_cam_ego[:3, :3].T @ cal.T_cam_ego[:3, 3]
        ms = lift_frame(det[fr.id], cal, depth[fr.id], cfg.lift, cuebias=cb)
        if fr.duplicate:
            continue
        ms = [m for m in ms if m.score >= cfg.tracker.low_score]
        cost = np.full((len(targets), len(ms)), 100.)
        for i, g in enumerate(targets):
            uv, _ = project(cal.K, cal.T_cam_ego, g['xyz'], cal.D)
            for j, m in enumerate(ms):
                if g['cls'] != m.cls:
                    continue
                a, b, c, d = m.box
                dx = abs(uv[0, 0] - (a+c)/2) / (c-a)
                dy = abs(uv[0, 1] - (b+d)/2) / (d-b)
                if max(dx, dy) <= .5:
                    cost[i, j] = dx+dy
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] > 1.:
                continue
            g, m = targets[i], ms[j]
            ray = m.xyz-C
            lat = np.cross([0., 0., 1.], ray)
            lat /= np.linalg.norm(lat)
            error = float((m.xyz-g['xyz']) @ lat)
            sigma = cfg.noise.lat[0] + cfg.noise.lat[1] * np.linalg.norm(ray)
            scale = report_lat_scale(m, cfg, cal)
            samples.append(dict(frame=fr.id, gt_id=g['id'], cls=m.cls, error_m=error, sigma_m=sigma,
                                normalised=error/sigma, eligible=int(scale != 1.)))
    return samples


def summary(samples, pairs, runs):
    chosen = [r for r in samples if r['eligible']]
    ids = sorted({r['gt_id'] for r in chosen})

    def rms(drop=None):
        return float(np.sqrt(np.mean([r['normalised']**2 for r in chosen if r['gt_id'] != drop])))

    loo = [rms(i) for i in ids]
    result = dict(total=len(samples), eligible=len(chosen), identities=len(ids), relative_rms=rms(),
                  leave_one_id_out=[min(loo), max(loo)], test={}, dev={})
    for seq in ('S01', 'S02'):
        e = np.array([r[-3:] for r in pairs if r[0] == seq])
        by_id = defaultdict(list)
        for r in pairs:
            if r[0] == seq:
                by_id[r[1]].append(r[-3:])
        # Use each ID once, irrespective of trajectory length.
        med = {k: np.median(np.abs(v), axis=0).tolist() for k, v in by_id.items()}
        result['test'][seq] = dict(n=len(e), median_px=np.median(abs(e), axis=0).tolist(),
                                   p90_px=np.percentile(abs(e), 90, axis=0).tolist(),
                                   signed_mean_px=e.mean(axis=0).tolist(), per_id_median_px=med,
                                   improved_vs_h=sum(v[2] < v[1] for v in med.values()))
    for name, run in zip(NAMES, runs):
        dev = json.loads((run / 'test_info.json').read_text())['dev_hota']
        result['dev'][name] = [100*dev['classes'][c]['HOTA'] for c in ('Car', 'Scooter')] + [dev['score']]
    return result


def render(out, stats):
    zh = setup()

    def t(cn, en):
        return cn if zh else en

    fig, ax = plt.subplots(2, 2, figsize=(13.6, 8.2))
    fig.subplots_adjust(left=.085, right=.965, top=.805, bottom=.125, hspace=.56, wspace=.26)
    fig.text(.05, .932, t('橫向位置更貼近影像，機車的 Dev 分數略降', 'Tighter bearings and the Dev score trade-off'), fontsize=21)
    fig.text(.05, .879, t('10j 沿用 10h 的深度與時間模型，只調整可靠框的橫向權重。上排和左下使用相鄰影像做離線比較。',
                         '10j changes only the lateral weight for reliable boxes. Three panels compare held-out image positions.'),
             fontsize=12, color='#4a6071')
    for i, seq in enumerate(('S01', 'S02')):
        s, a = stats['test'][seq], ax[0, i]
        a.grid(axis='x', color='#e5ecee')
        for j, name in enumerate(NAMES):
            m, q = s['median_px'][j], s['p90_px'][j]
            a.plot([0, q], [2-j]*2, lw=4, color=COLORS[j], alpha=.45)
            a.scatter([m], [2-j], s=75, color=COLORS[j], zorder=3)
            a.text(m, 2.23-j, f'{m:.2f}', ha='center', color=COLORS[j], fontsize=11)
            a.text(q+.6, 2-j, f'{q:.2f}', va='center', color=INK, fontsize=10)
        a.set(xlim=(0, 31), ylim=(-.5, 2.65))
        a.set_title(f'{seq}   ' + t('水平投影差距', 'Reprojection residual') + f'   (n = {s["n"]})')
        a.set_yticks([2, 1, 0], NAMES)
        a.set_xlabel(t('像素，圓點為中位數，線尾為第 90 百分位', 'Pixels, dot = median, line end = 90th percentile'))
    a = ax[1, 0]
    upper = max(max(v[1:]) for s in stats['test'].values() for v in s['per_id_median_px'].values())*1.1
    a.plot([0, upper], [0, upper], '--', color='#a4b5bd', lw=1)
    for i, (seq, s) in enumerate(stats['test'].items()):
        p = np.array(list(s['per_id_median_px'].values()))
        label = seq + t(f'   {s["improved_vs_h"]} / {len(p)} 條下降', f'   {s["improved_vs_h"]} / {len(p)} lower')
        a.scatter(p[:, 1], p[:, 2], color=COLORS[i], marker=['o', '^'][i], s=37, alpha=.8, label=label)
    a.set(xlim=(0, upper), ylim=(0, upper), xlabel='10h  (px)', ylabel='10j  (px)')
    a.set_title(t('各軌跡的中位數，虛線下方為改善', 'Per-ID medians below the line favour 10j'))
    a.legend(loc='upper left', frameon=False, fontsize=10)
    a = ax[1, 1]
    a.set_title(t('Dev M02  官方 HOTA', 'Dev M02  official HOTA'))
    a.set_axis_off()
    for j, label in enumerate([t('汽車', 'Car'), t('機車', 'Scooter'), t('總分', 'Overall')]):
        a.text(.32+.27*j, .87, label, ha='center', color='#52697b')
    for i, name in enumerate(NAMES):
        y = .66-.23*i
        a.axhline(y+.13, color='#e5ecee')
        a.text(.02, y, name, color=COLORS[i], va='center', fontsize=14)
        for j, v in enumerate(stats['dev'][name]):
            a.text(.32+.27*j, y, f'{v:.3f}', ha='center', va='center', fontsize=14)
    a.set(xlim=(0, 1), ylim=(0, 1))
    fig.text(.05, .038, t('投影差距以暫時排除當幀後的框中心內插為參考。框中心與真實 3D 中心不一定重合，無法據此推算 Kaggle 成績。',
                          'Image residuals use interpolation excluding the current exposure. Box centres may differ from true 3D centres.'),
             fontsize=10, color='#52697b')
    save(fig, out, '10_bearing_tradeoff')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('runs', nargs=3, type=Path)
    ap.add_argument('trace', type=Path)
    a = ap.parse_args()
    out = a.runs[-1] / 'analysis'
    out.mkdir(exist_ok=True)
    samples = calibration()
    pairs, _, _ = paired_metrics(a.runs, a.trace)
    stats = summary(samples, pairs, a.runs)
    render(out, stats)
    with (out / 'dev_lateral_errors.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=samples[0])
        w.writeheader()
        w.writerows(samples)
    with (out / 'lateral_pairs.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seq', 'id', 'cls', 'frame', 'lag_ms', 'interpolated_u_px', *NAMES])
        w.writerows(pairs)
    files = [Path(__file__), Path(__file__).with_name('t1_compare.py'), GT, a.trace / 'trace.csv']
    files += [d / ('submission_1' + s + '.csv') for d in a.runs for s in ('', '_tracks')]
    inputs = json.loads((a.runs[-1] / 'test_info.json').read_text())['input_sha256']
    for path, sha in inputs.items():
        if digest(ROOT / path) != sha:
            raise ValueError('Changed input: ' + path)
    inputs.update({str(f.resolve().relative_to(ROOT)): digest(f) for f in files})
    report = dict(runs=dict(zip(NAMES, [d.name for d in a.runs])), metrics=stats, inputs_sha256=inputs)
    (out / 'bearing_comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    print('normalised RMS', stats['relative_rms'], 'leave one out', stats['leave_one_id_out'])
    for seq, s in stats['test'].items():
        print(seq, s['median_px'], s['improved_vs_h'], '/', len(s['per_id_median_px']))


if __name__ == '__main__':
    main()
