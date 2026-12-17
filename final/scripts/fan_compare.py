#!/usr/bin/env python3
"""Fan bird's-eye view comparing two finished runs (analysis only; reads tracks.csv, never feeds predictions).

Same metric camera footprint as 07_fan_bev (scripts/fan_bev.py): ground texture warped onto the road plane, x
forward 0-80 m, y left +-35 m, 35 m reference line, Car and Scooter side by side. On top of it:
  grey        rows both runs output (same frame, class, within --tol m)
  arrow       rows that moved: nearest same-class row of A within --move m, drawn A -> B
  colour      rows only in the variant run B, one colour per B track id, joined in frame order
  red x       rows only in the baseline run A
  yellow ring Dev targets (development tag only)
Static sequences (Track01) are fixed-camera paths. Moving sequences (Track02) are per-frame ego positions, so a
joined line is the object's path in the moving ego frame, not a world path.

  python scripts/fan_compare.py outputs/run/<A> outputs/run/<B> <out_dir> [--tag dev_submission|submission_1|submission_2]
         [--seqs M01,M03] [--labels 30e,34b] [--tol 0.3] [--move 4] [--no-texture]

Writes <out_dir>/fan_compare_<tag>_<seq>.png/pdf, fan_compare_<tag>_diff.csv and fan_compare_<tag>_manifest.json.
--no-texture draws the same chart on a plain background (for checks that must not show camera images).
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from create_run import digest  # noqa: E402
from fan_bev import background, draw  # noqa: E402
from mot.dataset import DATASETS  # noqa: E402

GREY, RED, GT = '#7d7d7d', '#c0392b', '#ffe14f'


def load(run, tag):
    rows = defaultdict(list)
    with (Path(run) / f'{tag}_tracks.csv').open() as f:
        for r in csv.DictReader(f):
            rows[r['Id']].append((r['sequence'], r['track_id'], r['cls'], float(r['x']), float(r['y'])))
    return rows


def split(A, B, tol, move):
    """Per frame, greedy nearest same-class pairs: < tol m common, < move m moved (A row, B row); rest one-sided."""
    common, moved, only_b, only_a = [], [], [], []
    for fid in sorted(set(A) | set(B)):
        a, b = A.get(fid, []), B.get(fid, [])
        pairs = sorted((np.hypot(q[3]-r[3], q[4]-r[4]), i, j) for i, q in enumerate(a) for j, r in enumerate(b)
                       if q[2] == r[2])
        ua, ub = set(), set()
        for d, i, j in pairs:
            if d >= move or i in ua or j in ub:
                continue
            ua.add(i)
            ub.add(j)
            if d < tol:
                common.append((fid, *b[j]))
            else:
                moved.append(((fid, *a[i]), (fid, *b[j])))
        only_b += [(fid, *r) for j, r in enumerate(b) if j not in ub]
        only_a += [(fid, *q) for i, q in enumerate(a) if i not in ua]
    return common, moved, only_b, only_a


def frame_ids(run, tag, seq):
    with (Path(run) / f'{tag}_frame_manifest.csv').open() as f:
        return [r['Id'] for r in csv.DictReader(f) if r['sequence'] == seq]


def chart(seq, ids, road, label, common, moved, only_b, only_a, gt, static, labels, move):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6), layout='constrained')
    for ax, cls in zip(axes, ['Car', 'Scooter']):
        pick = lambda rows: [r for r in rows if r[1] == seq and r[3] == cls]  # noqa: E731
        c, b, a = pick(common), pick(only_b), pick(only_a)
        m = [(p, q) for p, q in moved if q[1] == seq and q[3] == cls]
        draw(ax, road, f'{cls}  /  same {len(c)}  /  moved {len(m)}  /  +{len(b)} {labels[1]}  /  -{len(a)} {labels[0]}')
        if gt:
            t = [o['xyz'][:2] for fid in ids for o in gt.get(fid, {}).get('targets', []) if o['cls'] == cls]
            if t:
                ax.scatter(*np.asarray(t).T, s=18, facecolors='none', edgecolors=GT, lw=.9, label='Dev target')
        if c:
            ax.scatter([r[4] for r in c], [r[5] for r in c], s=5, color=GREY, alpha=.55, label='Both runs')
        if m:
            p0 = np.array([[p[4], p[5]] for p, _ in m])
            p1 = np.array([[q[4], q[5]] for _, q in m])
            ax.quiver(*p0.T, *(p1-p0).T, angles='xy', scale_units='xy', scale=1, width=.0025, color='#202020',
                      alpha=.8, zorder=3, label=f'Moved {labels[0]} -> {labels[1]} (< {move:g} m)')
        paths = defaultdict(list)
        for r in sorted(b):
            paths[r[2]].append((r[4], r[5]))
        for j, (tid, p) in enumerate(sorted(paths.items(), key=lambda kv: -len(kv[1]))):
            xy = np.asarray(p)
            col = plt.cm.tab10(j % 10)
            ax.plot(*xy.T, lw=1.2 if static else .7, color=col, alpha=.9)
            ax.scatter(*xy.T, s=12, color=col, edgecolor='white', lw=.3, zorder=4,
                       label=f'Only {labels[1]} #{tid} ({len(p)})' if j < 6 else None)
        if a:
            ax.scatter([r[4] for r in a], [r[5] for r in a], marker='x', s=22, color=RED, lw=1.1, zorder=5,
                       label=f'Only {labels[0]}')
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='lower left', fontsize=7)
    mode = 'Static camera tracks' if static else 'Per-frame ego positions (moving ego frame), not world paths'
    fig.suptitle(f'{seq}   {labels[0]} -> {labels[1]}   |   {mode}   •   {label}\n'
                 'Ground-plane projection only. Upright objects stretch in the background.', fontsize=12)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a', help='baseline run directory')
    ap.add_argument('b', help='variant run directory')
    ap.add_argument('out', type=Path)
    ap.add_argument('--tag', default='dev_submission')
    ap.add_argument('--seqs', default='')
    ap.add_argument('--labels', default='A,B')
    ap.add_argument('--tol', type=float, default=0.3)
    ap.add_argument('--move', type=float, default=4.0, help='max shift still drawn as the same row moved')
    ap.add_argument('--no-texture', action='store_true')
    a = ap.parse_args()
    labels = a.labels.split(',')
    role = 'development' if a.tag == 'dev_submission' else 'test'
    track = '01' if a.tag == 'submission_1' else '02'
    A, B = load(a.a, a.tag), load(a.b, a.tag)
    common, moved, only_b, only_a = split(A, B, a.tol, a.move)
    gt = None
    if role == 'development':
        with (DATASETS['02'] / 'development/development_solution.csv').open() as f:
            gt = {r['Id']: json.loads(r['Target']) for r in csv.DictReader(f)}
    seqs = sorted({r[1] for r in common + only_b + only_a + [q for _, q in moved]})
    if a.seqs:
        seqs = [s for s in seqs if s in a.seqs.split(',')]
    a.out.mkdir(parents=True, exist_ok=True)
    made, sources = [], {}
    for seq in seqs:
        ids = frame_ids(a.b, a.tag, seq)
        static = track == '01'
        if a.no_texture:
            road, label, src = np.full((2, 2, 3), 237, np.uint8), 'plain background', {}
        else:
            road, label, src = background(DATASETS[track], role, seq, ids, static)
        fig = chart(seq, ids, road, label, common, moved, only_b, only_a, gt, static, labels, a.move)
        stem = a.out / f'fan_compare_{a.tag}_{seq}{"_plain" if a.no_texture else ""}'
        for ext in ('png', 'pdf'):
            fig.savefig(f'{stem}.{ext}', dpi=130)
            made.append(f'{stem.name}.{ext}')
        plt.close(fig)
        src['calibration_sha256'] = digest(DATASETS[track] / 'calibration' / (seq + '.json'))
        sources[seq] = src
    diff = a.out / f'fan_compare_{a.tag}_diff.csv'
    with diff.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['side', 'Id', 'sequence', 'track_id', 'cls', 'x', 'y', 'base_track_id', 'base_x', 'base_y'])
        w.writerows([(labels[1], *r, '', '', '') for r in only_b] + [(labels[0], *r, '', '', '') for r in only_a]
                    + [('moved', *q, p[2], p[4], p[5]) for p, q in moved])
    manifest = dict(script='scripts/fan_compare.py', script_sha256=digest(Path(__file__)), tag=a.tag, tol_m=a.tol, move_m=a.move,
                    baseline=dict(label=labels[0], run=str(a.a), tracks_sha256=digest(Path(a.a) / f'{a.tag}_tracks.csv')),
                    variant=dict(label=labels[1], run=str(a.b), tracks_sha256=digest(Path(a.b) / f'{a.tag}_tracks.csv')),
                    counts=dict(same=len(common), moved=len(moved), only_variant=len(only_b), only_baseline=len(only_a)),
                    charts=made, diff_csv=diff.name, background=sources)
    (a.out / f'fan_compare_{a.tag}_manifest.json').write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest['counts']), *made)


if __name__ == '__main__':
    main()
