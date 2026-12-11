#!/usr/bin/env python3
"""Dev M02 error decomposition of a run (analysis only; GT is read for evaluation, never fed to predictions).

1. Position error of outputs and of raw measurements, matched per frame to same-class TRACK GT (Hungarian, 4 m gate),
   split into the horizontal component along the camera ray (depth error, + = too far) and across it (lateral),
   binned by GT range: bias (median) and spread (MAD), per class.
2. Per GT TRACK object: frames in scope, frames matched within 2 m, delay of the first match, output ids used.
3. Unmatched outputs (FP-like) grouped by output id: frames, nearest GT kind.

  python scripts/t2/dev_errors.py outputs/run/<run>
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS, load_calib  # noqa: E402

DEV = DATASETS['02'] / 'development'
sys.path.insert(0, str(DEV))
import metric  # noqa: E402  (official, read-only: in_scope only)

BINS = [0, 10, 20, 30, 40, 50, 80]


def match(P, G, gate=4.0):
    if not len(P) or not len(G):
        return []
    D = np.linalg.norm(P[:, None, :] - G[None, :, :], axis=2)
    r, c = linear_sum_assignment(np.where(D < gate, D, 1e6))
    return [(i, j, D[i, j]) for i, j in zip(r, c) if D[i, j] < gate]


def decompose(p, g, cam):
    ray = g[:2] - cam[:2]
    u = ray / max(np.linalg.norm(ray), 1e-6)
    e = p[:2] - g[:2]
    return float(e @ u), float(u[0] * e[1] - u[1] * e[0]), float(p[2] - g[2])


def table(name, recs):
    print('\n%s: median along-ray (+ far) / MAD, median lateral / MAD, median dz, n' % name)
    for cls in ('Car', 'Scooter'):
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            e = np.array([r[1:] for r in recs if r[0] == cls and lo <= r[4] < hi])
            if len(e) < 5:
                continue
            mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))  # noqa: E731
            print('  %-7s %2d-%2d m: ray %+5.2f / %4.2f  lat %+5.2f / %4.2f  dz %+5.2f  n=%d' % (
                cls, lo, hi, np.median(e[:, 0]), mad(e[:, 0]), np.median(e[:, 1]), mad(e[:, 1]), np.median(e[:, 2]), len(e)))


def main(run):
    run = Path(run)
    cal = load_calib(DATASETS['02'], 'M02')
    cam = -cal.T_cam_ego[:3, :3].T @ cal.T_cam_ego[:3, 3]
    gt = {r['Id']: json.loads(r['Target']) for r in csv.DictReader(open(DEV / 'development_solution.csv'))}
    trk, det = defaultdict(list), defaultdict(list)
    for r in csv.DictReader(open(run / 'dev_submission_tracks.csv')):
        trk[r['Id']].append(r)
    for r in csv.DictReader(open(run / 'dev_submission_detections.csv')):
        det[r['Id']].append(r)
    out_err, meas_err = [], []
    per_gt = defaultdict(lambda: dict(cls=None, frames=[], hit=[], ids=set(), rng=[]))
    fp = defaultdict(lambda: defaultdict(int))
    for fid in sorted(gt):
        g = gt[fid]
        c = g['calibration']
        T = [o for o in g['targets'] if metric.in_scope(o['xyz'], c)]
        I = [o for o in g['ignore'] if metric.in_scope(o['xyz'], c)]
        k = int(fid.split('_')[1])
        for o in T:
            per_gt[o['id']]['cls'] = o['cls']
            per_gt[o['id']]['frames'].append(k)
            per_gt[o['id']]['rng'].append(float(np.hypot(*o['xyz'][:2])))
        for cls in ('Car', 'Scooter'):
            G = [o for o in T if o['cls'] == cls]
            Gx = np.array([o['xyz'] for o in G], float).reshape(-1, 3)
            P = [r for r in trk[fid] if r['cls'] == cls and
                 metric.in_scope([float(r['x']), float(r['y']), float(r['z'])], c)]
            Px = np.array([[float(r[a]) for a in 'xyz'] for r in P], float).reshape(-1, 3)
            used = set()
            for i, j, d in match(Px, Gx):
                out_err.append((cls, *decompose(Px[i], Gx[j], cam), float(np.hypot(*Gx[j][:2]))))
                if d < 2:
                    per_gt[G[j]['id']]['hit'].append(k)
                    per_gt[G[j]['id']]['ids'].add(P[i]['track_id'])
                used.add(i)
            for i, r in enumerate(P):
                if i in used:
                    continue
                dI = min([np.linalg.norm(Px[i] - np.array(o['xyz'])) for o in I if o['cls'] == cls], default=99)
                fp[r['track_id']]['ign' if dI < 2 else 'fp'] += 1
                fp[r['track_id']]['cls'] = cls
            M = [r for r in det[fid] if r['cls'] == cls and float(r['score']) >= 0.5]
            Mx = np.array([[float(r[a]) for a in 'xyz'] for r in M], float).reshape(-1, 3)
            for i, j, d in match(Mx, Gx):
                meas_err.append((cls, *decompose(Mx[i], Gx[j], cam), float(np.hypot(*Gx[j][:2]))))
    table('OUTPUT position error (matched within 4 m)', out_err)
    table('MEASUREMENT position error (score >= 0.5, matched within 4 m)', meas_err)
    print('\nGT TRACK objects: id cls frames_in_scope hit<2m first_frame delay(frames) range_at_first ids')
    tot_f = tot_h = tot_delay = 0
    for gid, d in sorted(per_gt.items(), key=lambda kv: -len(kv[1]['frames'])):
        f, h = d['frames'], sorted(set(d['hit']))
        delay = (h[0] - f[0]) if h else len(f)
        tot_f += len(f)
        tot_h += len(h)
        tot_delay += min(delay, len(f))
        print('  %-8s %-7s %3d %3d  f0=%3d delay=%3s r0=%5.1f ids=%s' % (
            gid, d['cls'], len(f), len(h), f[0], delay if h else 'never', d['rng'][0], ','.join(sorted(d['ids']))))
    print('total in-scope GT frames %d, hit %d, frames before first hit %d' % (tot_f, tot_h, tot_delay))
    print('\nunmatched outputs by id (fp = no TRACK / IGNORE within reach):')
    for tid, d in sorted(fp.items(), key=lambda kv: -kv[1]['fp']):
        if d['fp'] >= 3:
            print('  #%s %s fp=%d ign=%d' % (tid, d['cls'], d['fp'], d['ign']))


if __name__ == '__main__':
    main(sys.argv[1])
