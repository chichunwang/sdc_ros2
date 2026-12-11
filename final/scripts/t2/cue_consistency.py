#!/usr/bin/env python3
"""Depth-cue consistency per sequence, from a run's detections.csv (analysis only, no GT needed).

For each class and range bin: median log ratios ground/net and height/net, and the share of 3-cue measurements in
which one cue fails the leave-one-out consensus test of mot/lift.py (|r| > k) and which cue it is. Comparing Test
sequences with Dev M02 shows whether the Dev-calibrated cue model transfers (no answers are used).

  python scripts/t2/cue_consistency.py outputs/run/<run> [--k 3]
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mot.lift import LiftParams  # noqa: E402

BINS = [0, 15, 25, 35, 45, 60, 200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--k', type=float, default=3.0)
    ap.add_argument('--min-score', type=float, default=0.3)
    a = ap.parse_args()
    run = Path(a.run)
    p = LiftParams()
    rows = []
    for tag in ('dev_submission', 'submission_2'):
        f = run / ('%s_detections.csv' % tag)
        if f.exists():
            rows += list(csv.DictReader(open(f)))
    stats = defaultdict(list)
    drop = defaultdict(Counter)
    for r in rows:
        if float(r['score']) < a.min_score:
            continue
        seq = r['Id'].split('_')[0]
        cls = r['cls']
        z = {k: float(r['z_' + k]) for k in ('ground', 'height', 'net')}
        zc = float(r['zc'])
        b = np.searchsorted(BINS, zc) - 1
        key = (seq, cls, b)
        g = p.geom[cls]
        sig = dict(ground=g.sig_ground, height=g.sig_height, net=g.sig_net)
        ok = {k: v for k, v in z.items() if np.isfinite(v) and v > 0.5}
        stats[key].append((np.log(z['ground'] / z['net']) if 'ground' in ok and 'net' in ok else np.nan,
                           np.log(z['height'] / z['net']) if 'height' in ok and 'net' in ok else np.nan))
        if len(ok) < 3:
            drop[key]['n<3'] += 1
            continue
        ks = list(ok)
        lz = np.array([np.log(ok[k]) for k in ks])
        w = np.array([1.0 / np.interp(zc, *sig[k]) ** 2 for k in ks])
        res = []
        for i in range(3):
            o = np.arange(3) != i
            m = (w[o] * lz[o]).sum() / w[o].sum()
            res.append(abs(lz[i] - m) / np.sqrt(1 / w[i] + 1 / w[o].sum()))
        i = int(np.argmax(res))
        drop[key][ks[i] if res[i] > a.k else 'keep'] += 1
    print('seq cls range | median log(ground/net) log(height/net) | consensus (k=%.1f): keep / drop ground / height / net, n' % a.k)
    for key in sorted(stats):
        seq, cls, b = key
        s = np.array(stats[key])
        d = drop[key]
        n3 = sum(v for k, v in d.items() if k != 'n<3')
        if len(s) < 10:
            continue
        print('%s %-7s %3d-%3d | %+.3f %+.3f | keep %3d  g %3d  h %3d  n %3d  (3-cue %d, <3 cues %d)' % (
            seq, cls, BINS[b], BINS[b + 1], np.nanmedian(s[:, 0]), np.nanmedian(s[:, 1]),
            d['keep'], d['ground'], d['height'], d['net'], n3, d['n<3']))


if __name__ == '__main__':
    main()
