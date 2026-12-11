#!/usr/bin/env python3
"""Rows output by run B but not by run A (and vice versa), grouped by B's (or A's) track id (analysis only).

A row matches when the other run has a same-class output within 0.3 m in the same frame. On Dev each group is
labelled with the GT kind of its rows (T = within 2 m of a TRACK, I = IGNORE, none).

  python scripts/t2/diff_runs.py outputs/run/<A> outputs/run/<B> [--tag submission_2|dev_submission]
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
from mot.dataset import DATASETS  # noqa: E402


def load(run, tag):
    d = defaultdict(list)
    for r in csv.DictReader(open(Path(run) / ('%s_tracks.csv' % tag))):
        d[r['Id']].append((r['track_id'], r['cls'], np.array([float(r[k]) for k in 'xyz'])))
    return d


def groups(X, Y, gt, tol=0.3):
    g = defaultdict(lambda: dict(n=0, frames=[], rng=[], T=0, I=0, none=0, cls=None))
    for fid, rows in X.items():
        for tid, cls, p in rows:
            if any(c == cls and np.linalg.norm(q - p) < tol for _, c, q in Y.get(fid, [])):
                continue
            k = (fid.split('_')[0], tid)
            e = g[k]
            e['n'] += 1
            e['cls'] = cls
            e['frames'].append(int(fid.split('_')[1]))
            e['rng'].append(float(np.hypot(p[0], p[1])))
            if gt:
                o = gt[fid]
                dT = min([np.linalg.norm(p - np.array(t['xyz'])) for t in o['targets'] if t['cls'] == cls], default=99)
                dI = min([np.linalg.norm(p - np.array(t['xyz'])) for t in o['ignore'] if t['cls'] == cls], default=99)
                e['T' if dT < 2 else 'I' if dI < 2 else 'none'] += 1
    return g


def show(title, g, gt):
    tot = sum(e['n'] for e in g.values())
    print('\n%s: %d rows in %d tracks' % (title, tot, len(g)))
    for (seq, tid), e in sorted(g.items(), key=lambda kv: -kv[1]['n']):
        lab = ' T=%d I=%d none=%d' % (e['T'], e['I'], e['none']) if gt else ''
        print('  %s #%s %-7s n=%3d frames %d-%d range %.0f-%.0f m%s' % (
            seq, tid, e['cls'], e['n'], min(e['frames']), max(e['frames']), min(e['rng']), max(e['rng']), lab))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--tag', default='submission_2')
    ap.add_argument('--tol', type=float, default=0.3, help='same-class distance (m) for a row to count as present')
    a = ap.parse_args()
    gt = None
    if a.tag == 'dev_submission':
        gt = {r['Id']: json.loads(r['Target']) for r in
              csv.DictReader(open(DATASETS['02'] / 'development/development_solution.csv'))}
    A, B = load(a.a, a.tag), load(a.b, a.tag)
    show('only in B (%s)' % Path(a.b).name, groups(B, A, gt, a.tol), gt)
    show('only in A (%s)' % Path(a.a).name, groups(A, B, gt, a.tol), gt)


if __name__ == '__main__':
    main()
