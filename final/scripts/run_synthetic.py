#!/usr/bin/env python3
"""Synthetic back-end benchmark (no real data needed): detector-only vs tracker variants.

    scripts/dev.sh exec python scripts/run_synthetic.py

Creates outputs/run/track00_test_YYMMDDHHmm with results.csv, a validated example submission,
timings.csv, test_info.json and analysis/ figures. All numbers are SYNTHETIC (simulated
detector noise), they only check that evaluation, ego-motion compensation and the activity
gate behave as designed; they say nothing about real Kaggle scores.
"""
from dataclasses import asdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np  # noqa: E402

from create_run import create_run  # noqa: E402
from mot.geometry import in_scope, transform  # noqa: E402
from mot.hota import ALPHAS, evaluate  # noqa: E402
from mot.submission import validate_submission, write_submission  # noqa: E402
from mot.synthetic import simulate  # noqa: E402
from mot.tracker import OnlineTracker, TrackerConfig  # noqa: E402

SCENARIOS = {
    'static': dict(mode='static'),
    'moving': dict(mode='moving'),
    'moving_pose_noise': dict(mode='moving', pose_noise=0.05),
}
SEEDS = (0, 1, 2)
N_FRAMES = 200
VARIANTS = {
    'D0_detector_only': None,
    'T1_tracker_no_gate': TrackerConfig(activity_gate=False),
    'T2_tracker_gate': TrackerConfig(),
}
# reference categorical palette (dataviz skill), slots 1-3, fixed order
COLORS = dict(D0_detector_only='#257de0', T1_tracker_no_gate='#f47230', T2_tracker_gate='#00b894')
CLS_COLORS = dict(Car='#257de0', Scooter='#f47230')
TEXT2 = '#666666'


def run_variant(sim, cfg):
    frames = sim['frames']
    preds, timings = [], []
    if cfg is None:
        nid = 0
        for f in frames:
            objs = []
            for c, p, s in f['dets']:
                if s >= 0.5:
                    nid += 1
                    objs.append((str(nid), c, *map(float, p)))
            preds.append(objs)
        return preds, timings
    tr = OnlineTracker(cfg)
    for f in frames:
        t0 = time.perf_counter()
        out = tr.step(f['timestamp_ns'], f['T_world_ego'], f['dets'], f['duplicate'])
        timings.append((time.perf_counter() - t0) * 1e3)
        preds.append(out)
    return preds, timings


def scope_for(sim):
    cam = sim['camera']
    return lambda seq, xyz: in_scope(cam['K'], cam['T_cam_ego'], xyz)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def style(ax):
    ax.grid(True, color='#e6e6e6', linewidth=0.6)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT2, labelsize=8)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    t_start = time.perf_counter()
    run = create_run('test', '00')
    ana = run / 'analysis'
    ana.mkdir()
    info_path = run / 'test_info.json'
    info = json.loads(info_path.read_text(encoding='utf-8'))
    rows, curves, keep = [], {}, {}
    for scen, kw in SCENARIOS.items():
        for seed in SEEDS:
            sim = simulate(n_frames=N_FRAMES, seed=seed, **kw)
            gt = {'S01': [f['gt'] for f in sim['frames']]}
            for name, cfg in VARIANTS.items():
                preds, timings = run_variant(sim, cfg)
                r = evaluate(gt, {'S01': preds}, scope_for(sim))
                rows.append(dict(scenario=scen, seed=seed, variant=name, score=round(r['score'], 3),
                                 **{'%s_%s' % (c, m): round(r[c][m], 4)
                                    for c in ('Car', 'Scooter') for m in ('HOTA', 'DetA', 'AssA', 'LocA')},
                                 n_pred=sum(len(p) for p in preds)))
                curves[(scen, seed, name)] = r
                if scen == 'moving' and seed == 0:
                    keep[name] = (sim, preds, timings)
            print('%-18s seed %d  ' % (scen, seed) + '  '.join(
                '%s %.1f' % (row['variant'].split('_')[0], row['score']) for row in rows[-len(VARIANTS):]))

    with (run / 'results.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for scen in SCENARIOS:
        for name in VARIANTS:
            s = [r['score'] for r in rows if r['scenario'] == scen and r['variant'] == name]
            summary['%s/%s' % (scen, name)] = dict(mean=round(float(np.mean(s)), 2), std=round(float(np.std(s)), 2))

    # example submission + timings from moving seed 0, T2
    sim, preds, timings = keep['T2_tracker_gate']
    sub = run / 'submission_synthetic_moving_seed0.csv'
    write_submission(sub, [(f['frame_id'], p) for f, p in zip(sim['frames'], preds)])
    sub_errors = validate_submission(sub, [f['frame_id'] for f in sim['frames']])
    with (run / 'timings.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['idx', 'timestamp_ns', 'backend', 'n_dets', 'n_out', 'step_ms'])
        for k, (fr, p, ms) in enumerate(zip(sim['frames'], preds, timings)):
            w.writerow([k, fr['timestamp_ns'], 'cpu_numpy', len(fr['dets']), len(p), '%.3f' % ms])

    # ---------------------------------------------------------------- figures
    figs = []

    def save(fig, stem):
        for ext in ('png', 'pdf'):
            fig.savefig(ana / ('%s.%s' % (stem, ext)), dpi=150, bbox_inches='tight')
            figs.append('%s.%s' % (stem, ext))
        plt.close(fig)

    # 01 BEV (world frame) for moving seed 0
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, name in zip(axes, ('T1_tracker_no_gate', 'T2_tracker_gate')):
        sim, preds, _ = keep[name]
        tracks_gt = {}
        for f in sim['frames']:
            for o in f['gt']:
                tracks_gt.setdefault(o['id'], []).append(transform(f['T_world_ego_true'], o['xyz'])[0])
        for pts in tracks_gt.values():
            pts = np.array(pts)
            ax.plot(pts[:, 0], pts[:, 1], color='#c8c8c8', linewidth=1.0, zorder=1)
        ego = np.array([f['T_world_ego_true'][:3, 3] for f in sim['frames']])
        ax.plot(ego[:, 0], ego[:, 1], color='#191919', linewidth=2, zorder=3, label='ego')
        out = {}
        for f, p in zip(sim['frames'], preds):
            for tid, c, x, y, z in p:
                out.setdefault((tid, c), []).append(transform(f['T_world_ego_true'], [x, y, z])[0])
        for (tid, c), pts in out.items():
            pts = np.array(pts)
            ax.plot(pts[:, 0], pts[:, 1], '.', ms=2.5, color=CLS_COLORS[c], zorder=2)
        for c, col in CLS_COLORS.items():
            ax.plot([], [], '.', color=col, ms=8, label='output %s' % c)
        ax.plot([], [], color='#c8c8c8', label='GT (moving + temporary stop)')
        ax.set_title('%s: %d output tracks' % (name, len(out)), fontsize=10)
        ax.set_xlabel('world x (m)')
        style(ax)
    axes[0].set_ylabel('world y (m)')
    axes[0].legend(fontsize=8, frameon=False, loc='upper left')
    fig.suptitle('SYNTHETIC moving scene, seed 0 - parked vehicles (y = -5.5, -7, 14) should not be output',
                 fontsize=10)
    save(fig, '01_bev_tracks')

    # 02 per-frame counts
    sim, preds, _ = keep['T2_tracker_gate']
    scope = scope_for(sim)
    n_gt = [int(scope('S01', np.array([o['xyz'] for o in f['gt'] if o['status'] == 'TRACK']).reshape(-1, 3)).sum())
            for f in sim['frames']]
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot([len(f['dets']) for f in sim['frames']], color='#257de0', lw=2, label='detections (all scores)')
    ax.plot(n_gt, color='#191919', lw=2, label='GT TRACK in scope')
    ax.plot([len(p) for p in preds], color='#00b894', lw=2, label='T2 outputs')
    ax.set_xlabel('frame')
    ax.set_ylabel('count')
    ax.legend(fontsize=8, frameon=False)
    style(ax)
    ax.set_title('SYNTHETIC moving seed 0: per-frame counts', fontsize=10)
    save(fig, '02_detection_stats')

    # 03 timing
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(timings, color='#00b894', lw=2)
    ax.set_xlabel('frame')
    ax.set_ylabel('tracker step (ms)')
    style(ax)
    ax.set_title('Tracker step time (CPU numpy), median %.2f ms' % float(np.median(timings)), fontsize=10)
    save(fig, '03_timing')

    # 04 score by scenario / variant + HOTA vs alpha
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))
    xs = np.arange(len(SCENARIOS))
    wbar = 0.26
    for k, name in enumerate(VARIANTS):
        m = [summary['%s/%s' % (s, name)]['mean'] for s in SCENARIOS]
        sd = [summary['%s/%s' % (s, name)]['std'] for s in SCENARIOS]
        ax1.bar(xs + (k - 1) * wbar, m, wbar - 0.02, yerr=sd, color=COLORS[name], label=name,
                error_kw=dict(ecolor=TEXT2, lw=1))
        for x, v in zip(xs + (k - 1) * wbar, m):
            ax1.text(x, v + 1.5, '%.1f' % v, ha='center', fontsize=7, color=TEXT2)
    ax1.set_xticks(xs, list(SCENARIOS))
    ax1.set_ylabel('score = 100 x mean(HOTA Car, Scooter)')
    ax1.legend(fontsize=8, frameon=False)
    ax1.set_title('SYNTHETIC score, mean +/- std over seeds %s' % (SEEDS,), fontsize=10)
    style(ax1)
    for name in VARIANTS:
        r = curves[('moving', 0, name)]
        ax2.plot(ALPHAS, 50 * (r['Car']['HOTA_alpha'] + r['Scooter']['HOTA_alpha']), color=COLORS[name],
                 lw=2, marker='o', ms=4, label=name)
    ax2.set_xlabel('alpha (similarity threshold; 1 - d/4 m)')
    ax2.set_ylabel('HOTA_alpha x 100 (class mean)')
    ax2.legend(fontsize=8, frameon=False)
    ax2.set_title('SYNTHETIC moving seed 0: HOTA per threshold', fontsize=10)
    style(ax2)
    save(fig, '04_hota_breakdown')

    manifest = dict(run=run.name, synthetic=True, sources={p: sha(run / p) for p in ('results.csv', 'timings.csv',
                                                                                    sub.name)},
                    figures=figs)
    (ana / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    lines = ['# %s analysis (SYNTHETIC)' % run.name, '',
             '合成場景的後端驗證：偵測雜訊是模擬的，分數不代表真實 Kaggle 成績。', '',
             '| scenario / variant | score mean | std |', '| --- | --- | --- |']
    lines += ['| %s | %.2f | %.2f |' % (k, v['mean'], v['std']) for k, v in summary.items()]
    lines += ['', '- `01_bev_tracks`：world 俯視圖，灰線是 GT，點是輸出（藍 Car、橘 Scooter）。',
              '- `02_detection_stats`：每幀偵測數、範圍內 GT TRACK 數、T2 輸出數。',
              '- `03_timing`：追蹤器每幀耗時。',
              '- `04_hota_breakdown`：各情境三種變體分數，以及 moving seed 0 各門檻的 HOTA。']
    (ana / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    info.update(status='success', version='synthetic-backend-v0', seed=list(SEEDS), frame_count=N_FRAMES,
                parameters=dict(scenarios=SCENARIOS, variants={k: (asdict(v) if v else 'score>=0.5, new id per det')
                                                               for k, v in VARIANTS.items()}),
                summary=summary, submission_check=sub_errors or 'ok',
                timings_seconds=dict(total=round(time.perf_counter() - t_start, 2)),
                score_source='own HOTA implementation on synthetic GT (not official)')
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=1))
    print('submission check:', sub_errors or 'ok')
    print(run)


if __name__ == '__main__':
    main()
