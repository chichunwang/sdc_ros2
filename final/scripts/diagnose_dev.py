#!/usr/bin/env python3
"""Error breakdown of a run's Dev submission against M02 GT (analysis only, no effect on predictions).

FP-like outputs: nearest same-class GT distance -> <2 m 'ok', 2-4 m 'loc', IGNORE <2 m 'ign', else 'ghost'.
FN: TRACK GT in scope without an output within 2 m -> was a raw measurement within 2 m / 4 m?
"""
import csv, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS
DEV = DATASETS['02'] / 'development'
sys.path.insert(0, str(DEV))
import metric  # noqa: E402  (official, read-only; used for in_scope only)


def main(run):
    run = Path(run)
    gt = {r['Id']: json.loads(r['Target']) for r in csv.DictReader(open(DEV / 'development_solution.csv'))}
    trk, det = {}, {}
    for r in csv.DictReader(open(run / 'dev_submission_tracks.csv')):
        trk.setdefault(r['Id'], []).append(r)
    for r in csv.DictReader(open(run / 'dev_submission_detections.csv')):
        det.setdefault(r['Id'], []).append(r)
    out, fn = Counter(), Counter()
    seen_gt = set()           # GT ids that already had a matching output earlier (track was active)
    fn_meas2 = Counter()
    ghost_tracks = Counter()
    for fid, g in gt.items():
        cal = g['calibration']
        T = [o for o in g['targets'] if metric.in_scope(o['xyz'], cal)]
        I = [o for o in g['ignore'] if metric.in_scope(o['xyz'], cal)]
        P = [r for r in trk.get(fid, []) if metric.in_scope([float(r['x']), float(r['y']), float(r['z'])], cal)]
        for r in P:
            p = np.array([float(r['x']), float(r['y']), float(r['z'])])
            dT = min([np.linalg.norm(p - o['xyz']) for o in T if o['cls'] == r['cls']], default=99)
            dI = min([np.linalg.norm(p - o['xyz']) for o in I if o['cls'] == r['cls']], default=99)
            dX = min([np.linalg.norm(p - o['xyz']) for o in T + I if o['cls'] != r['cls']], default=99)
            k = 'ok' if dT < 2 else 'ign' if dI < 2 else 'loc' if min(dT, dI) < 4 else 'wrongcls' if dX < 2 else 'ghost'
            out[r['cls'], k] += 1
            if k == 'ghost':
                ghost_tracks[r['cls'], r['track_id']] += 1
        for o in T:
            if any(r['cls'] == o['cls'] and np.linalg.norm(np.array([float(r['x']), float(r['y']), float(r['z'])]) - o['xyz']) < 2 for r in P):
                seen_gt.add(o['id'])
                continue
            dm = min([np.linalg.norm(np.array([float(r['x']), float(r['y']), float(r['z'])]) - o['xyz'])
                      for r in det.get(fid, []) if r['cls'] == o['cls']], default=99)
            fn[o['cls'], 'meas<2' if dm < 2 else 'meas<4' if dm < 4 else 'meas<8' if dm < 8 else 'nomeas'] += 1
            if dm < 2:
                fn_meas2[o['cls'], 'after_first_output' if o['id'] in seen_gt else 'before_first_output'] += 1
    print('outputs:', sorted(out.items()))
    print('FN     :', sorted(fn.items()))
    print('FN with meas<2 m:', sorted(fn_meas2.items()))
    print('ghost tracks (frames):', ghost_tracks.most_common(15))


if __name__ == '__main__':
    main(sys.argv[1])
