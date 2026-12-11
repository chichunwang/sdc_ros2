#!/usr/bin/env python3
"""Draw a run's measurements, output tracks and (Dev) GT on the images -> <run>/analysis/overlay/.

  python scripts/render_overlay.py outputs/run/<run> [--tag dev_submission] [--frames 0:198:10] [--track-ids 9,34]
Boxes: measurement boxes (blue Car / orange Scooter). Dots: output track centres projected (label = id).
GT: green = TRACK, red = IGNORE (Dev only). Read-only with respect to predictions.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS, iter_frames  # noqa: E402

BGR = {'Car': (255, 128, 0), 'Scooter': (0, 140, 255)}


def proj(calib, xyz):
    pc = calib.T_cam_ego[:3, :3] @ np.asarray(xyz, float) + calib.T_cam_ego[:3, 3]
    if pc[2] <= 0.2:
        return None
    uv, _ = cv2.projectPoints(pc[None], np.zeros(3), np.zeros(3), calib.K, calib.D)
    return tuple(int(round(v)) for v in uv[0, 0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--tag', default='dev_submission')
    ap.add_argument('--frames', default='0:100000:10', help='start:stop:step over frame index in each sequence')
    ap.add_argument('--track-ids', default='', help='only frames where one of these output ids appears')
    ap.add_argument('--scale', type=float, default=0.75)
    a = ap.parse_args()
    run = Path(a.run)
    out = run / 'analysis' / 'overlay'
    out.mkdir(parents=True, exist_ok=True)
    track, role = ('02', 'development') if a.tag == 'dev_submission' else (
        ('01', 'test') if a.tag == 'submission_1' else ('02', 'test'))
    det, trk = defaultdict(list), defaultdict(list)
    for r in csv.DictReader(open(run / ('%s_detections.csv' % a.tag))):
        det[r['Id']].append(r)
    for r in csv.DictReader(open(run / ('%s_tracks.csv' % a.tag))):
        trk[r['Id']].append(r)
    gt = {}
    if role == 'development':
        gt = {r['Id']: json.loads(r['Target']) for r in
              csv.DictReader(open(DATASETS['02'] / 'development/development_solution.csv'))}
    s0, s1, st = (int(v) for v in a.frames.split(':'))
    want = set(a.track_ids.split(',')) - {''}
    n = 0
    for fr in iter_frames(DATASETS[track], role):
        if not (s0 <= fr.index < s1 and (fr.index - s0) % st == 0) and not want:
            continue
        if want and not any(r['track_id'] in want for r in trk[fr.id]):
            continue
        im = cv2.imread(str(fr.image_path))
        for r in det[fr.id]:
            x1, y1, x2, y2 = (int(float(r[k])) for k in ('x1', 'y1', 'x2', 'y2'))
            cv2.rectangle(im, (x1, y1), (x2, y2), BGR[r['cls']], 1)
            cv2.putText(im, '%.0f' % float(r['zc']), (x1, y2 + 14), 0, 0.45, BGR[r['cls']], 1)
        g = gt.get(fr.id, {})
        for kind, col in (('targets', (0, 200, 0)), ('ignore', (0, 0, 230))):
            for o in g.get(kind, []):
                uv = proj(fr.calib, o['xyz'])
                if uv:
                    cv2.drawMarker(im, uv, col, cv2.MARKER_TILTED_CROSS, 14, 2)
                    cv2.putText(im, '%s %.0f' % (o['id'], o['xyz'][0]), (uv[0] + 6, uv[1] + 16), 0, 0.45, col, 1)
        for r in trk[fr.id]:
            xyz = [float(r[k]) for k in ('x', 'y', 'z')]
            uv = proj(fr.calib, xyz)
            if uv:
                cv2.circle(im, uv, 6, BGR[r['cls']], -1)
                cv2.putText(im, '#%s %.0fm' % (r['track_id'], xyz[0]), (uv[0] + 6, uv[1] - 6), 0, 0.6, (255, 255, 255), 2)
        cv2.putText(im, '%s  dup=%d' % (fr.id, fr.duplicate), (10, 30), 0, 0.9, (255, 255, 255), 2)
        if a.scale != 1:
            im = cv2.resize(im, None, fx=a.scale, fy=a.scale)
        cv2.imwrite(str(out / ('%s.jpg' % fr.id)), im, [cv2.IMWRITE_JPEG_QUALITY, 85])
        n += 1
    print('wrote', n, 'frames ->', out)


if __name__ == '__main__':
    main()
