#!/usr/bin/env python3
"""Ego-frame bird's-eye view of the rows two runs disagree on, plus world speed of each differing track
(analysis only; reads finished outputs and released poses, never feeds predictions).

Row match: same frame, same class, within --tol m (ego frame). Left: ego-frame BEV (x forward, y left) of A's rows
(grey) and the rows only in B (colour per B track id) / only in A (red x). Right: world-frame speed of every
B-only track over its own lifetime (central difference of its world positions over +-2 frames).

  python scripts/t2/bev_diff.py outputs/run/<A> outputs/run/<B> <out_png_stem> [--tag submission_2] [--seqs M03,M04]
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS, iter_frames  # noqa: E402
from mot.geometry import transform  # noqa: E402


def load(run, tag):
    d = defaultdict(list)
    for r in csv.DictReader(open(Path(run) / f'{tag}_tracks.csv')):
        d[r['Id']].append((r['sequence'], r['track_id'], r['cls'], np.array([float(r['x']), float(r['y']), float(r['z'])])))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('out')
    ap.add_argument('--tag', default='submission_2')
    ap.add_argument('--seqs', default='')
    ap.add_argument('--tol', type=float, default=0.3)
    ap.add_argument('--min-rows', type=int, default=1)
    a = ap.parse_args()
    role = 'development' if a.tag == 'dev_submission' else 'test'
    A, B = load(a.a, a.tag), load(a.b, a.tag)
    poses = {}
    for fr in iter_frames(DATASETS['02'], role):
        poses[fr.id] = (fr.T_ref_ego, fr.timestamp_ns * 1e-9)
    seqs = sorted({k.split('_')[0] for k in poses})
    if a.seqs:
        seqs = [s for s in seqs if s in a.seqs.split(',')]

    def only(X, Y):
        res = defaultdict(list)
        for fid, rows in X.items():
            for seq, tid, cls, p in rows:
                if not any(c == cls and np.linalg.norm(q - p) < a.tol for _, _, c, q in Y.get(fid, [])):
                    res[(seq, tid, cls)].append((fid, p))
        return res

    onlyB, onlyA = only(B, A), only(A, B)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(seqs)
    fig, axs = plt.subplots(n, 2, figsize=(13, 4.6 * n), squeeze=False, gridspec_kw=dict(width_ratios=[1.25, 1]))
    summary = []
    cmap = plt.get_cmap('tab10')
    for i, seq in enumerate(seqs):
        ax, ax2 = axs[i]
        base = np.array([p for fid, rows in A.items() if fid.startswith(seq) for s, _, _, p in rows])
        if len(base):
            ax.scatter(-base[:, 1], base[:, 0], s=2, c='#c8c8c8', label='A rows (%d)' % len(base))
        k = 0
        for (s, tid, cls), rows in sorted(onlyB.items(), key=lambda kv: -len(kv[1])):
            if s != seq or len(rows) < a.min_rows:
                continue
            P = np.array([p for _, p in rows])
            col = cmap(k % 10)
            ax.scatter(-P[:, 1], P[:, 0], s=6, color=col, label='B only #%s %s (%d)' % (tid, cls, len(rows)))
            fids = sorted(f for f, _ in rows)
            W = np.array([transform(poses[f][0], p)[0] for f, p in sorted(rows)])
            T = np.array([poses[f][1] for f in fids])
            fr = np.array([int(f.split('_')[-1]) for f in fids])
            if len(W) >= 3:
                v = [np.linalg.norm(W[min(j + 2, len(W) - 1), :2] - W[max(j - 2, 0), :2]) /
                     max(T[min(j + 2, len(T) - 1)] - T[max(j - 2, 0)], 1e-3) for j in range(len(W))]
                ax2.plot(fr, v, '.-', color=col, ms=3, lw=1, label='#%s' % tid)
                summary.append((seq, tid, cls, len(rows), int(fr[0]), int(fr[-1]), float(np.median(v)),
                                float(np.hypot(P[:, 0], P[:, 1]).min()), float(np.hypot(P[:, 0], P[:, 1]).max())))
            k += 1
        XA = [p for (s, _, _), rows in onlyA.items() if s == seq for _, p in rows]
        if XA:
            XA = np.array(XA)
            ax.scatter(-XA[:, 1], XA[:, 0], s=14, marker='x', color='red', label='A only (%d)' % len(XA))
        ax.plot([0], [0], marker='^', color='k', ms=9)
        ax.set_title('%s ego-frame BEV (x forward, y left)' % seq)
        ax.set_xlabel('-y (m, right +)')
        ax.set_ylabel('x forward (m)')
        ax.set_xlim(-25, 25)
        ax.set_ylim(-5, 60)
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc='upper right', markerscale=2)
        ax2.set_title('%s: world speed of B-only tracks' % seq)
        ax2.set_xlabel('frame')
        ax2.set_ylabel('m/s')
        ax2.axhline(1.0, color='k', ls=':', lw=1)
        ax2.grid(alpha=0.3)
        if k:
            ax2.legend(fontsize=7)
    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}.{ext}', dpi=120)
    print('B-only tracks: seq id cls rows f0-f1 median_world_speed range_min-max')
    for s in sorted(summary, key=lambda x: -x[3]):
        print('  %s #%s %s n=%d f%d-%d v=%.2f m/s r=%.1f-%.1f m' % s)
    print('A-only rows:', sum(len(v) for v in onlyA.values()))
    (Path(f'{out}.json')).write_text(json.dumps(dict(a=a.a, b=a.b, tag=a.tag, b_only=summary,
                                                    a_only_rows=sum(len(v) for v in onlyA.values())), indent=1))


if __name__ == '__main__':
    main()
