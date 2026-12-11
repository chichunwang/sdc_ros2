#!/usr/bin/env python3
"""Dev M02 2D detection recall by range for cached detectors (analysis only).

A GT object (TRACK or IGNORE, in scope) is 'found' when a same-class detection with score >= thr
contains its projected centre. Also reports the number of detections per frame (FP proxy).
  python scripts/eval_det_recall.py yolo11x_1440 yolo11x_2560 ...
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS, iter_frames  # noqa: E402
from mot.detect import load_cache  # noqa: E402

WANT = {'Car': (2,), 'Scooter': (3, 1)}
BINS = [0, 15, 25, 35, 45, 80]


def main(tags, thr=0.3):
    ds = DATASETS['02']
    sys.path.insert(0, str(ds / 'development'))
    import metric
    gt = {r['Id']: json.loads(r['Target']) for r in csv.DictReader(open(ds / 'development/development_solution.csv'))}
    frames = list(iter_frames(ds, 'development'))
    for tag in tags:
        _, dets = load_cache(ROOT / 'outputs/cache/det' / tag / 'M02.json')
        hit = {c: np.zeros(len(BINS) - 1) for c in WANT}
        tot = {c: np.zeros(len(BINS) - 1) for c in WANT}
        ndet = 0
        for fr in frames:
            D = dets[fr.id]
            D = D[D[:, 4] >= thr]
            ndet += int(np.isin(D[:, 5], [1, 2, 3]).sum())
            g = gt[fr.id]
            for o in g['targets'] + g['ignore']:
                if not metric.in_scope(o['xyz'], g['calibration']):
                    continue
                pc = fr.calib.T_cam_ego[:3, :3] @ o['xyz'] + fr.calib.T_cam_ego[:3, 3]
                uv, _ = cv2.projectPoints(pc[None], np.zeros(3), np.zeros(3), fr.calib.K, fr.calib.D)
                u, v = uv[0, 0]
                b = np.searchsorted(BINS, np.hypot(*o['xyz'][:2])) - 1
                tot[o['cls']][b] += 1
                up = 1.0 if o['cls'] == 'Scooter' else 0.1   # scooter centre is at rider height, above the motorcycle box
                ok = [(d[0] <= u <= d[2] and d[1] - up * (d[3] - d[1]) <= v <= d[3]) for d in D if int(d[5]) in WANT[o['cls']]]
                hit[o['cls']][b] += any(ok)
        line = '%-22s dets/frame %5.1f ' % (tag, ndet / len(frames))
        for c in WANT:
            line += ' | %s ' % c + ' '.join('%3.0f%%' % (100 * h / max(t, 1)) for h, t in zip(hit[c], tot[c]))
            line += ' (all %.1f%%)' % (100 * hit[c].sum() / tot[c].sum())
        print(line)
    print('range bins (m):', BINS)


if __name__ == '__main__':
    main(sys.argv[1:])
