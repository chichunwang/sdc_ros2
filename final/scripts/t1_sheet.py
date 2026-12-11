#!/usr/bin/env python3
"""Diagnostics only: contact sheets of tracker traces (scripts/t1_trace.py) for visual checks.

  python scripts/t1_sheet.py outputs/cache/t1/<name> --seq S01 --uids 3,9 [--n 8] [--track 01]
  python scripts/t1_sheet.py outputs/cache/t1/<name> --seq S01 --frames 0:478:40      (full frames, all tracks)

Per uid: n frames spread over the track's life, each a crop around the track box with the box drawn
(green = output this frame, yellow = active not output, red = not active) and a caption
"frame / out id / state / range / img_state". Writes <dir>/sheets/*.jpg.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS  # noqa: E402


def fl(r, k):
    try:
        return float(r[k])
    except ValueError:
        return np.nan


def colour(r):
    if r['output'] == '1':
        return (0, 220, 0)
    if r['active'] == '1':
        return (0, 220, 255)
    return (0, 0, 255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace_dir')
    ap.add_argument('--seq', required=True)
    ap.add_argument('--uids', default='')
    ap.add_argument('--frames', default='')
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--track', default='01')
    ap.add_argument('--crop', type=int, default=260)
    a = ap.parse_args()
    d = Path(a.trace_dir)
    rows = [r for r in csv.DictReader(open(d / 'trace.csv')) if r['seq'] == a.seq]
    by_uid, by_fr = defaultdict(list), defaultdict(list)
    for r in rows:
        by_uid[int(r['uid'])].append(r)
        by_fr[int(r['frame'])].append(r)
    meas = defaultdict(list)
    for r in csv.DictReader(open(d / 'meas.csv')):
        if r['seq'] == a.seq:
            meas[int(r['frame'])].append(r)
    img_dir = DATASETS[a.track] / 'rgb' / a.seq
    out = d / 'sheets'
    out.mkdir(exist_ok=True)
    if a.frames:
        s0, s1, st = (int(v) for v in a.frames.split(':'))
        tiles = []
        for k in range(s0, s1, st):
            im = cv2.imread(str(img_dir / ('%05d.png' % k)))
            for m in meas[k]:
                x1, y1, x2, y2 = (int(fl(m, c)) for c in ('x1', 'y1', 'x2', 'y2'))
                cv2.rectangle(im, (x1, y1), (x2, y2), (200, 200, 200), 1)
            for r in by_fr[k]:
                if r['tsu'] != '0' or np.isnan(fl(r, 'x1')):
                    continue
                x1, y1, x2, y2 = (int(fl(r, c)) for c in ('x1', 'y1', 'x2', 'y2'))
                cv2.rectangle(im, (x1, y1), (x2, y2), colour(r), 2)
                cv2.putText(im, '%s%s %.0f' % (r['uid'], ('#' + r['out_id']) if r['out_id'] else '', fl(r, 'rng')),
                            (x1, y1 - 4), 0, 0.5, colour(r), 1)
            cv2.putText(im, '%s %d' % (a.seq, k), (10, 30), 0, 1.0, (255, 255, 255), 2)
            tiles.append(cv2.resize(im, None, fx=0.5, fy=0.5))
        rows_ = [np.hstack(tiles[i:i + 2] + [np.zeros_like(tiles[0])] * (2 - len(tiles[i:i + 2])))
                 for i in range(0, len(tiles), 2)]
        p = out / ('%s_frames_%s.jpg' % (a.seq, a.frames.replace(':', '-')))
        cv2.imwrite(str(p), np.vstack(rows_), [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(p)
        return
    for uid in [int(u) for u in a.uids.split(',') if u]:
        rs = [r for r in by_uid[uid] if r['tsu'] == '0' and not np.isnan(fl(r, 'x1'))]
        if not rs:
            continue
        pick = [rs[int(i)] for i in np.linspace(0, len(rs) - 1, min(a.n, len(rs)))]
        tiles = []
        C = a.crop
        for r in pick:
            k = int(r['frame'])
            im = cv2.imread(str(img_dir / ('%05d.png' % k)))
            x1, y1, x2, y2 = (int(fl(r, c)) for c in ('x1', 'y1', 'x2', 'y2'))
            for m in meas[k]:
                mx1, my1, mx2, my2 = (int(fl(m, c)) for c in ('x1', 'y1', 'x2', 'y2'))
                cv2.rectangle(im, (mx1, my1), (mx2, my2), (200, 200, 200), 1)
            cv2.rectangle(im, (x1, y1), (x2, y2), colour(r), 2)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            H, W = im.shape[:2]
            xa, ya = int(np.clip(cx - C, 0, W - 2 * C)), int(np.clip(cy - C * 0.6, 0, H - int(1.2 * C)))
            crop = im[ya:ya + int(1.2 * C), xa:xa + 2 * C].copy()
            cap = 'f%d %s %s r%.0f %s' % (k, ('#' + r['out_id']) if r['out_id'] else '-', r['act_by'] or
                                          ('act' if r['active'] == '1' else 'inact'), fl(r, 'rng'), r['img_state'] or '')
            cv2.putText(crop, cap, (5, 18), 0, 0.55, (255, 255, 255), 2)
            tiles.append(crop)
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        p = out / ('%s_uid%d.jpg' % (a.seq, uid))
        cv2.imwrite(str(p), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(p)


if __name__ == '__main__':
    main()
