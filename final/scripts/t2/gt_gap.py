#!/usr/bin/env python3
"""Why the Dev M02 score stays near 59: where the missed TRACK rows go (analysis only; GT used for evaluation).

Inputs: a run (dev_submission.csv, dev_submission_tracks.csv) and the fn_release.csv written for it by
scripts/t2/fn_release.py. Outputs in <out>:
  50_gt_gap.png/pdf   (a) every in-scope GT TRACK row by outcome, per class; (b) official HOTA of the run against the
                      real GT and against counterfactual GT variants (objects moved to IGNORE); (c) world BEV of M02:
                      GT TRACK paths coloured by their maximum speed over the whole clip, never-moving TRACK objects
                      marked, run outputs as dots
  gt_gap.json         numbers in the figure

Counterfactual GT = the same development_solution.csv with chosen object ids moved from 'targets' to 'ignore' (the
official IGNORE rule then absorbs predictions within 2 m). It only re-scores the same predictions; nothing is fed back.

  python scripts/t2/gt_gap.py <run> <fn_release_dir> <out_dir>
"""
import csv
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS, iter_frames  # noqa: E402
from mot.geometry import transform  # noqa: E402

DEV = DATASETS['02'] / 'development'
BUCKETS = [('hit', 'output within 2 m', '#4caf50'),
           ('A', 'GT never/slow moving (< 1 m/s now)', '#9e9e9e'),
           ('B', 'car beyond 45 m output range', '#795548'),
           ('C', 'no detection nearby', '#e53935'),
           ('D', 'measurement 2-4 m off', '#ff9800'),
           ('E', 'track not yet released', '#1e88e5'),
           ('F', 'other', '#8e24aa')]


def load_metric():
    spec = importlib.util.spec_from_file_location('official_metric', DEV / 'metric.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bucket(r):
    if r['reason'] == 'hit':
        return 'hit'
    if float(r['v_gt']) < 1.0:
        return 'A'
    if r['reason'] == 'range' or (r['cls'] == 'Car' and float(r['rng']) > 45):
        return 'B'
    if r['reason'] == 'no_track' and r['sub'] in ('no_meas', 'meas_far'):
        return 'C'
    if r['reason'] == 'no_track' and r['sub'] == 'meas<4':
        return 'D'
    if r['reason'] == 'inactive' or (r['reason'] == 'no_track' and r['sub'] == 'meas<2'):
        return 'E'
    return 'F'


def main(run, fn_dir, out):
    run, fn_dir, out = Path(run), Path(fn_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    metric = load_metric()
    sol = pd.read_csv(DEV / 'development_solution.csv', dtype=str, keep_default_na=False)
    sub = pd.read_csv(run / 'dev_submission.csv', dtype=str, keep_default_na=False)
    poses, ts = {}, {}
    for fr in iter_frames(DATASETS['02'], 'development'):
        poses[fr.id], ts[fr.id] = fr.T_ref_ego, fr.timestamp_ns * 1e-9
    gt = {r['Id']: json.loads(r['Target']) for r in sol.to_dict('records')}

    # whole-clip maximum speed of every GT object (centred difference over +-3 frames)
    W, lab = defaultdict(dict), defaultdict(set)
    for f in sorted(gt):
        for key in ('targets', 'ignore'):
            for o in gt[f][key]:
                W[o['id']][f] = transform(poses[f], np.array(o['xyz'], float))[0]
                lab[o['id']].add(key)
    vmax = {}
    for gid, d in W.items():
        fs = sorted(d)
        P = np.array([d[f][:2] for f in fs])
        t = np.array([ts[f] for f in fs])
        sp = [np.linalg.norm(P[min(i + 3, len(fs) - 1)] - P[max(i - 3, 0)]) /
              max(t[min(i + 3, len(fs) - 1)] - t[max(i - 3, 0)], 1e-3) for i in range(len(fs))]
        vmax[gid] = float(max(sp)) if len(fs) > 1 else 0.0
    never = sorted(g for g in W if 'targets' in lab[g] and vmax[g] < 1.0)

    rows = list(csv.DictReader(open(fn_dir / 'fn_release.csv')))
    cnt = Counter((r['cls'], bucket(r)) for r in rows)

    def rescore(move):
        s = sol.copy()

        def mv(t):
            d = json.loads(t)
            keep = [o for o in d['targets'] if o['id'] not in move]
            d['ignore'] = d['ignore'] + [o for o in d['targets'] if o['id'] in move]
            d['targets'] = keep
            return json.dumps(d, separators=(',', ':'))
        if move:
            s['Target'] = s['Target'].map(mv)
        truth, pred = metric.decode_records(s, sub)
        r = list(metric.evaluate(truth, pred)['tracks'].values())[0]
        cls = r.get('classes') or r.get('per_class') or {}
        return dict(score=float(r['score']), classes={c: float(v['HOTA']) if isinstance(v, dict) else float(v)
                                                     for c, v in cls.items()}, raw_keys=sorted(r))

    far_sc = sorted({r['gid'] for r in rows if r['cls'] == 'Scooter' and float(r['rng']) > 45})
    scen = [('official GT', []),
            ('never-moving TRACK -> IGNORE (%d objs)' % len(never), never)]
    res = []
    for name, move in scen:
        res.append((name, rescore(move)))
        print(name, res[-1][1])

    fig = plt.figure(figsize=(18, 7.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.6])
    ax = fig.add_subplot(gs[0])
    for i, cls in enumerate(('Car', 'Scooter')):
        tot = sum(v for (c, _), v in cnt.items() if c == cls)
        bottom = 0
        for key, name, col in BUCKETS:
            v = cnt.get((cls, key), 0)
            ax.bar(i, v, bottom=bottom, color=col, label=name if i == 0 else None, width=.6)
            if v >= 8:
                ax.text(i, bottom + v / 2, '%d (%.0f%%)' % (v, 100 * v / tot), ha='center', va='center', fontsize=8,
                        color='w' if key in ('hit', 'A', 'B', 'E', 'F') else 'k')
            bottom += v
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Car (%d rows)' % sum(v for (c, _), v in cnt.items() if c == 'Car'),
                        'Scooter (%d rows)' % sum(v for (c, _), v in cnt.items() if c == 'Scooter')])
    ax.set_ylabel('in-scope GT TRACK rows')
    ax.set_title('(a) what happened to every GT TRACK row')
    ax.legend(fontsize=7, loc='upper right')

    ax = fig.add_subplot(gs[1])
    names = [n for n, _ in res]
    x = np.arange(len(res))
    for j, (c, col) in enumerate((('score', 'k'), ('Car', 'tab:red'), ('Scooter', 'tab:blue'))):
        vals = [r['score'] if c == 'score' else 100 * r['classes'].get(c, np.nan) for _, r in res]
        b = ax.bar(x + (j - 1) * .25, vals, .25, color=col, label='HOTA ' + ('mean' if c == 'score' else c))
        for xi, v in zip(x + (j - 1) * .25, vals):
            ax.text(xi, v + .5, '%.1f' % v, ha='center', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8, rotation=8)
    ax.set_ylim(0, 100)
    ax.set_title('(b) same predictions, official metric, GT variants')
    ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[2])
    eg = np.array([poses[k][:2, 3] for k in sorted(poses)])
    ax.plot(eg[:, 0], eg[:, 1], '-', color='0.6', lw=4, alpha=.4, label='ego path')
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(0, 12))
    for gid, d in W.items():
        if 'targets' not in lab[gid]:
            continue
        P = np.array([d[f][:2] for f in sorted(d)])
        ax.plot(P[:, 0], P[:, 1], '-', color=sm.to_rgba(vmax[gid]), lw=2.2)
        if gid in never:
            ax.plot(P[:, 0].mean(), P[:, 1].mean(), 'o', mfc='none', mec='m', ms=14, mew=2)
            ax.text(P[:, 0].mean(), P[:, 1].mean() + 2.2, gid, color='m', fontsize=8, ha='center')
    out_pts = defaultdict(list)
    for r in csv.DictReader(open(run / 'dev_submission_tracks.csv')):
        p = transform(poses[r['Id']], np.array([float(r['x']), float(r['y']), float(r['z'])]))[0]
        out_pts[r['cls']].append(p[:2])
    for cls, col in (('Car', 'tab:red'), ('Scooter', 'tab:blue')):
        P = np.array(out_pts[cls])
        ax.plot(P[:, 0], P[:, 1], '.', color=col, ms=2, alpha=.6, label='output ' + cls)
    ax.plot([], [], 'o', mfc='none', mec='m', ms=10, mew=2, label='TRACK but never >= 1 m/s in the clip')
    ax.set_aspect('equal')
    ax.set_xlim(120, 260)
    ax.set_ylim(-25, 15)
    ax.set_xlabel('world x [m]')
    ax.set_ylabel('world y [m]')
    ax.set_title('(c) M02 world BEV (second half): GT TRACK paths coloured by max speed')
    plt.colorbar(sm, ax=ax, label='GT max speed over the clip [m/s]', shrink=.7)
    ax.legend(fontsize=7, loc='lower left')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / ('50_gt_gap.' + ext), dpi=140)
    json.dump(dict(buckets={'%s|%s' % k: v for k, v in cnt.items()}, never_moving_track=never,
                   never_rows={g: sum(1 for r in rows if r['gid'] == g) for g in never},
                   vmax={g: round(v, 2) for g, v in vmax.items()}, scenarios=res, far_scooters=far_sc),
              open(out / 'gt_gap.json', 'w'), indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:4])
