#!/usr/bin/env python3
"""Ego-frame bird's-eye snapshots of Dev frames (analysis only; GT is drawn for evaluation, never fed back).

Each panel = one frame in the current ego frame (x forward up, y left to the left):
  black circle + id   GT TRACK          grey x + id   GT IGNORE (both from development_solution.csv)
  small dots          lifted measurements (meas.csv; red Car, blue Scooter; hollow if score < 0.5)
  coloured square     tracker state (trace.csv), label #uid, filled if output this frame, arrow = world
                      velocity rotated into ego (1 s)
A focus uid can be highlighted; its whole ego-frame history up to the frame is drawn as a thin line.

  python scripts/t2/bev_frames.py <trace_dir> <out_stem> --frames 30:52:2 [--focus 42] [--xlim 0 70] [--ylim -15 15]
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS, iter_frames  # noqa: E402
from mot.geometry import inv_T, transform  # noqa: E402

DEV = DATASETS['02'] / 'development'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('out')
    ap.add_argument('--frames', required=True)
    ap.add_argument('--focus', default='')
    ap.add_argument('--xlim', nargs=2, type=float, default=(0, 70))
    ap.add_argument('--ylim', nargs=2, type=float, default=(-15, 15))
    ap.add_argument('--cols', type=int, default=4)
    a = ap.parse_args()
    lo, hi, st = (int(v) for v in a.frames.split(':'))
    frames = ['M02_%05d' % k for k in range(lo, hi + 1, st)]
    focus = set(a.focus.split(',')) - {''}

    poses = {fr.id: fr.T_ref_ego for fr in iter_frames(DATASETS['02'], 'development')}
    gt = {r['Id']: json.loads(r['Target']) for r in csv.DictReader(open(DEV / 'development_solution.csv'))}
    trace, meas, hist = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in csv.DictReader(open(Path(a.trace) / 'trace.csv')):
        if r['dup'] == '0':
            trace[r['Id']].append(r)
            hist[r['uid']].append((r['Id'], np.array([float(r['wx']), float(r['wy']), float(r['wz'])])))
    for r in csv.DictReader(open(Path(a.trace) / 'meas.csv')):
        meas[r['Id']].append(r)

    n = len(frames)
    cols = min(a.cols, n)
    rows = (n + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(3.6 * cols, 5.2 * rows), squeeze=False)
    for ax, fid in zip(axs.flat, frames):
        T_ew = inv_T(poses[fid])
        for o in gt.get(fid, {}).get('targets', []):
            ax.plot(o['xyz'][1], o['xyz'][0], 'o', mfc='none', mec='k', ms=9, mew=1.3)
            ax.text(o['xyz'][1] - .6, o['xyz'][0] + .6, o['id'], fontsize=6.5, clip_on=True)
        for o in gt.get(fid, {}).get('ignore', []):
            ax.plot(o['xyz'][1], o['xyz'][0], 'x', color='0.5', ms=7)
            ax.text(o['xyz'][1] - .6, o['xyz'][0] - 1.8, o['id'], fontsize=6, color='0.5', clip_on=True)
        for m in meas.get(fid, []):
            col = 'tab:red' if m['cls'] == 'Car' else 'tab:blue'
            full = float(m['score']) >= 0.5
            ax.plot(float(m['y']), float(m['x']), '.', color=col, ms=7 if full else 5, alpha=1 if full else .45)
        for r in trace.get(fid, []):
            uid = r['uid']
            p = np.array([float(r['ex']), float(r['ey'])])
            col = 'tab:red' if r['cls'] == 'Car' else 'tab:blue'
            hl = uid in focus
            ax.plot(p[1], p[0], 's', ms=8 if hl else 5, mec='m' if hl else col,
                    mfc=col if r['output'] == '1' else 'none', mew=2 if hl else 1)
            v = T_ew[:2, :2] @ np.array([float(r['vx']), float(r['vy'])])
            ax.annotate('', (p[1] + v[1], p[0] + v[0]), (p[1], p[0]),
                        arrowprops=dict(arrowstyle='->', color='m' if hl else col, lw=1.2 if hl else .7))
            ax.text(p[1] + .8, p[0] - .4, '#' + uid, fontsize=6.5 if hl else 5.5, color='m' if hl else col, clip_on=True)
            if hl:
                h = np.array([transform(T_ew, w)[0] for f, w in hist[uid] if f <= fid])
                ax.plot(h[:, 1], h[:, 0], '-', color='m', lw=.8)
        ax.set_xlim(a.ylim[1], a.ylim[0])
        ax.set_ylim(*a.xlim)
        ax.set_aspect('equal')
        ax.grid(alpha=.25)
        ax.set_title(fid, fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in list(axs.flat)[n:]:
        ax.axis('off')
    fig.suptitle('ego BEV (x fwd up, y left): o GT TRACK, x GT IGNORE, . measurement (red Car / blue Scooter), '
                 '■ track (filled = output), arrow = world velocity 1 s, magenta = focus %s' % ','.join(sorted(focus)),
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .97))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(out.with_suffix('.' + ext), dpi=130)
    print('wrote', out.with_suffix('.png'))


if __name__ == '__main__':
    main()
