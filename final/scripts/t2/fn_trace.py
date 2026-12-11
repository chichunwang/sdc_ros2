#!/usr/bin/env python3
"""Why is a Dev GT TRACK object missed? Per frame: GT range, GT world speed, nearest same-class measurement (distance,
score, rider flag, depth cues) and whether an output was within 2 m (analysis only; GT never feeds predictions).

  python scripts/t2/fn_trace.py outputs/run/<run> S_110 S_465 [...] [--every 3]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('ids', nargs='+')
    ap.add_argument('--every', type=int, default=3)
    a = ap.parse_args()
    run = Path(a.run)
    ds = DATASETS['02']
    poses, ts = {}, {}
    for fr in iter_frames(ds, 'development'):
        poses[fr.id], ts[fr.id] = fr.T_ref_ego, fr.timestamp_ns * 1e-9
    gt = {r['Id']: json.loads(r['Target']) for r in csv.DictReader(open(ds / 'development/development_solution.csv'))}
    det, trk = defaultdict(list), defaultdict(list)
    for r in csv.DictReader(open(run / 'dev_submission_detections.csv')):
        det[r['Id']].append(r)
    for r in csv.DictReader(open(run / 'dev_submission_tracks.csv')):
        trk[r['Id']].append(r)
    for gid in a.ids:
        seq = []
        for fid in sorted(gt):
            for kind in ('targets', 'ignore'):
                for o in gt[fid][kind]:
                    if str(o['id']) == gid:
                        seq.append((fid, kind[0].upper(), o['cls'], np.array(o['xyz'], float)))
        if not seq:
            print(gid, 'not found')
            continue
        W = np.array([transform(poses[f], p)[0] for f, _, _, p in seq])
        T = np.array([ts[f] for f, *_ in seq])
        path = float(np.linalg.norm(np.diff(W[:, :2], axis=0), axis=1).sum())
        print('\n=== %s %s: %d frames %s..%s, world net %.1f m, path %.1f m, mean speed %.2f m/s' % (
            gid, seq[0][2], len(seq), seq[0][0], seq[-1][0], np.linalg.norm(W[-1, :2] - W[0, :2]), path,
            path / max(T[-1] - T[0], 1e-3)))
        print('  frame  kind range  v_gt | meas: d   score rider  z_g   z_h   z_n   zc | out<2m')
        for k, (fid, kind, cls, p) in enumerate(seq):
            if k % a.every and k != len(seq) - 1:
                continue
            v = np.linalg.norm(W[min(k + 2, len(W) - 1), :2] - W[max(k - 2, 0), :2]) / max(
                T[min(k + 2, len(T) - 1)] - T[max(k - 2, 0)], 1e-3)
            M = [r for r in det[fid] if r['cls'] == cls]
            best = None
            for r in M:
                d = np.linalg.norm(np.array([float(r[c]) for c in 'xyz']) - p)
                if best is None or d < best[0]:
                    best = (d, r)
            out = [r['track_id'] for r in trk[fid] if r['cls'] == cls and
                   np.linalg.norm(np.array([float(r[c]) for c in 'xyz']) - p) < 2]
            if best is None:
                ms = '   -'
            else:
                d, r = best
                ms = '%5.1f %.2f %d %5.1f %5.1f %5.1f %5.1f' % (d, float(r['score']), int(r['rider']), float(r['z_ground']),
                                                          float(r['z_height']), float(r['z_net']), float(r['zc']))
            print('  %s %s %5.1f %5.2f | %s | %s' % (fid, kind, np.hypot(p[0], p[1]), v, ms, ','.join(out)))


if __name__ == '__main__':
    main()
