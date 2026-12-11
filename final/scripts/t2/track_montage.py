#!/usr/bin/env python3
"""Image crops of chosen output tracks over their output life, tiled into one montage per call (analysis only).

Each tile: crop around the projected output centre, all measurement boxes thin (blue Car / orange Scooter, 'R' =
merged rider), the box nearest the output centre thick, and a caption with frame, track id, output range, score.
On Dev, GT TRACK (green) / IGNORE (red) centres are marked.

  python scripts/t2/track_montage.py outputs/run/<run> --tag submission_2 --tracks M04:11 M04:8 [--n 6] [--name x]
Writes <run>/analysis/montage_<name>.jpg
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS, iter_frames  # noqa: E402

BGR = {'Car': (255, 128, 0), 'Scooter': (0, 140, 255)}


def proj(calib, xyz):
    pc = calib.T_cam_ego[:3, :3] @ np.asarray(xyz, float) + calib.T_cam_ego[:3, 3]
    if pc[2] <= 0.2:
        return None
    uv, _ = cv2.projectPoints(pc[None], np.zeros(3), np.zeros(3), calib.K, calib.D)
    return int(round(uv[0, 0, 0])), int(round(uv[0, 0, 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--tag', default='submission_2')
    ap.add_argument('--tracks', nargs='+', required=True, help='SEQ:ID ...')
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--tile', type=int, default=320)
    ap.add_argument('--name', default=None)
    a = ap.parse_args()
    run = Path(a.run)
    role = 'development' if a.tag == 'dev_submission' else 'test'
    ds = DATASETS['01'] if a.tag == 'submission_1' else DATASETS['02']
    det, trk = defaultdict(list), defaultdict(list)
    for r in csv.DictReader(open(run / ('%s_detections.csv' % a.tag))):
        det[r['Id']].append(r)
    for r in csv.DictReader(open(run / ('%s_tracks.csv' % a.tag))):
        trk[(r['sequence'], r['track_id'])].append(r)
    gt = {}
    if role == 'development':
        gt = {r['Id']: json.loads(r['Target']) for r in csv.DictReader(open(ds / 'development/development_solution.csv'))}
    want = {}
    for s in a.tracks:
        seq, tid = s.split(':')
        rows = trk[(seq, tid)]
        if not rows:
            print('no rows for', s)
            continue
        idx = np.unique(np.linspace(0, len(rows) - 1, min(a.n, len(rows))).round().astype(int))
        for i in idx:
            want.setdefault(rows[i]['Id'], []).append((s, rows[i]))
    frames = {fr.id: fr for fr in iter_frames(ds, role) if fr.id in want}
    tiles = defaultdict(list)
    for fid, items in want.items():
        fr = frames[fid]
        im = cv2.imread(str(fr.image_path))
        for r in det[fid]:
            x1, y1, x2, y2 = (int(float(r[k])) for k in ('x1', 'y1', 'x2', 'y2'))
            cv2.rectangle(im, (x1, y1), (x2, y2), BGR[r['cls']], 1)
            if int(r['rider']):
                cv2.putText(im, 'R', (x1, y1 - 2), 0, 0.4, BGR[r['cls']], 1)
        for kind, col in (('targets', (0, 200, 0)), ('ignore', (0, 0, 230))):
            for o in gt.get(fid, {}).get(kind, []):
                uv = proj(fr.calib, o['xyz'])
                if uv:
                    cv2.drawMarker(im, uv, col, cv2.MARKER_TILTED_CROSS, 12, 2)
        for s, r in items:
            xyz = [float(r[k]) for k in 'xyz']
            uv = proj(fr.calib, xyz)
            if uv is None:
                continue
            best, bd = None, 1e9
            for d in det[fid]:
                if d['cls'] != r['cls']:
                    continue
                cx, cy = 0.5 * (float(d['x1']) + float(d['x2'])), 0.5 * (float(d['y1']) + float(d['y2']))
                dd = np.hypot(cx - uv[0], cy - uv[1])
                if dd < bd:
                    best, bd = d, dd
            crop = im.copy()
            cap = '%s #%s %.0fm' % (fid, r['track_id'], np.hypot(xyz[0], xyz[1]))
            if best is not None:
                x1, y1, x2, y2 = (int(float(best[k])) for k in ('x1', 'y1', 'x2', 'y2'))
                cv2.rectangle(crop, (x1, y1), (x2, y2), (255, 255, 255), 2)
                cap += ' s%.2f%s' % (float(best['score']), ' R' if int(best['rider']) else '')
            cv2.circle(crop, uv, 4, (255, 0, 255), -1)
            half = max(90, int(2.5 * (max(x2 - x1, y2 - y1) if best is not None else 60)))
            u0, v0 = int(np.clip(uv[0] - half, 0, im.shape[1] - 2 * half)), int(np.clip(uv[1] - half * 0.65, 0, im.shape[0] - 1.3 * half))
            c = crop[v0:v0 + int(1.3 * half), u0:u0 + 2 * half]
            c = cv2.resize(c, (a.tile, int(a.tile * 0.65)))
            cv2.rectangle(c, (0, 0), (a.tile, 16), (0, 0, 0), -1)
            cv2.putText(c, cap, (3, 12), 0, 0.4, (255, 255, 255), 1)
            tiles[s].append((fid, c))
    rows = []
    for s in a.tracks:
        t = [c for _, c in sorted(tiles.get(s, []))]
        if not t:
            continue
        while len(t) < a.n:
            t.append(np.zeros_like(t[0]))
        rows.append(np.hstack(t[:a.n]))
    out = run / 'analysis'
    out.mkdir(exist_ok=True)
    name = a.name or '_'.join(s.replace(':', '-') for s in a.tracks)[:80]
    p = out / ('montage_%s.jpg' % name)
    cv2.imwrite(str(p), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(p)


if __name__ == '__main__':
    main()
