#!/usr/bin/env python3
"""COCO 'truck' boxes in Track02: metric height and what they are (analysis only; Dev GT is read for labels only).

For every truck box (score >= --min-score) the script computes the ground-contact depth (same ground cue as the lift,
Car geometry) and the metric height H = undistorted box height x ground depth. A truck box overlapped by a car box
(IoU >= 0.3, car score >= 0.3) is marked 'covered' (the car box already gives a measurement).
Dev M02: the box gets the GT label of the nearest projected GT centre inside it (TRACK Car / IGNORE / none).

  python scripts/t2/truck_audit.py <out_dir> [--min-score 0.3]
Writes <out>/truck_boxes.csv and <out>/30_truck_height.png/.pdf.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS, iter_frames, sequences  # noqa: E402
from mot.lift import CAR, LiftParams, _iou, _undistort, depth_cues  # noqa: E402

DEV = DATASETS['02'] / 'development'


def project(calib, xyz):
    import cv2
    pc = calib.T_cam_ego[:3, :3] @ np.asarray(xyz, float) + calib.T_cam_ego[:3, 3]
    if pc[2] <= 0.5:
        return None
    uv, _ = cv2.projectPoints(pc[None], np.zeros(3), np.zeros(3), calib.K, calib.D)
    return uv[0, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--min-score', type=float, default=0.3)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = LiftParams()
    gt = {r['Id']: json.loads(r['Target']) for r in csv.DictReader(open(DEV / 'development_solution.csv'))}
    ds = DATASETS['02']
    rows = []
    for role in ('development', 'test'):
        for seq in sequences(ds, role):
            dets = json.load(open(ROOT / 'outputs/cache/det/yolo11x_1440' / f'{seq}.json'))['frames']
            for fr in iter_frames(ds, role, seq):
                if fr.duplicate:
                    continue
                raw = np.array(dets[fr.id], float).reshape(-1, 6)
                cars = raw[(raw[:, 5] == 2) & (raw[:, 4] >= 0.3)]
                for x1, y1, x2, y2, s, c in raw[(raw[:, 5] == 7) & (raw[:, 4] >= a.min_score)]:
                    box = [x1, y1, x2, y2]
                    cues = depth_cues(fr.calib, CAR, box, np.nan, p)
                    nb, nt = _undistort(fr.calib, [[0.5 * (x1 + x2), y2], [0.5 * (x1 + x2), y1]])
                    zg = cues['ground']
                    cut = y2 >= fr.calib.height - p.border or y1 <= p.border
                    side = x1 <= p.border or x2 >= fr.calib.width - p.border
                    H = float((nb[1] - nt[1]) * zg) if np.isfinite(zg) and not cut else np.nan
                    cover = max([_iou(box, cb[:4]) for cb in cars], default=0.)
                    lab, gid, grng = '', '', np.nan
                    if role == 'development':
                        best = None
                        for kind in ('targets', 'ignore'):
                            for o in gt[fr.id][kind]:
                                uv = project(fr.calib, o['xyz'])
                                if uv is None or not (x1 <= uv[0] <= x2 and y1 <= uv[1] <= y2):
                                    continue
                                rg = float(np.hypot(o['xyz'][0], o['xyz'][1]))
                                if not np.isfinite(zg) or best is None or abs(rg - zg) < abs(best[2] - zg):
                                    best = (('TRACK_' if kind == 'targets' else 'IGNORE_') + o['cls'], str(o['id']), rg)
                        lab, gid, grng = best if best else ('none', '', np.nan)
                    rows.append(dict(seq=seq, role=role, Id=fr.id, score=round(float(s), 3), x1=round(x1, 1),
                                     y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1), w_px=round(x2 - x1, 1),
                                     h_px=round(y2 - y1, 1), zg=round(zg, 2) if np.isfinite(zg) else '',
                                     H=round(H, 2) if np.isfinite(H) else '', side_cut=int(side), vcut=int(cut),
                                     car_iou=round(cover, 2), covered=int(cover >= 0.3), gt=lab, gid=gid,
                                     gt_rng=round(grng, 1) if np.isfinite(grng) else ''))
    with open(out / 'truck_boxes.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # summary
    from collections import Counter
    print('truck boxes (score >= %.2f, distinct images):' % a.min_score)
    for seq in sorted({r['seq'] for r in rows}):
        R = [r for r in rows if r['seq'] == seq]
        U = [r for r in R if not r['covered']]
        Hs = np.array([r['H'] for r in U if r['H'] != ''], float)
        print('  %s: %d boxes, %d not covered by a car box; H (not covered) p10/50/90 = %s' % (
            seq, len(R), len(U), np.round(np.percentile(Hs, [10, 50, 90]), 2) if len(Hs) else '-'))
    D = [r for r in rows if r['role'] == 'development' and not r['covered']]
    print('Dev uncovered truck boxes by GT label:', sorted(Counter(r['gt'] for r in D).items()))
    for lab in sorted({r['gt'] for r in D}):
        Hs = [r['H'] for r in D if r['gt'] == lab and r['H'] != '']
        ids = Counter(r['gid'] for r in D if r['gt'] == lab)
        print('  %-14s H: %s  ids: %s' % (lab, np.round(np.percentile(Hs, [0, 50, 100]), 2) if Hs else '-',
                                         dict(ids.most_common(8))))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    bins = np.arange(0.8, 4.6, 0.1)
    ax = axs[0]
    for lab, col in (('TRACK_Car', '#2a7de1'), ('IGNORE_Car', '#999999'), ('none', '#e8833a')):
        Hs = [r['H'] for r in D if r['gt'] == lab and r['H'] != '']
        if Hs:
            ax.hist(Hs, bins=bins, alpha=0.7, label='%s (n=%d)' % (lab, len(Hs)), color=col)
    ax.set_title('Dev M02: truck boxes without a car box, by GT')
    ax.set_xlabel('metric height H = box height x ground depth (m)')
    ax.set_ylabel('boxes')
    ax.legend()
    ax = axs[1]
    for seq, col in (('M01', '#2a7de1'), ('M03', '#3aa655'), ('M04', '#e8833a')):
        Hs = [r['H'] for r in rows if r['seq'] == seq and not r['covered'] and r['H'] != '']
        if Hs:
            ax.hist(Hs, bins=bins, histtype='step', lw=2, label='%s (n=%d)' % (seq, len(Hs)), color=col)
    ax.set_title('Test: truck boxes without a car box')
    ax.set_xlabel('metric height H (m)')
    ax.legend()
    for ax in axs:
        ax.axvline(2.3, color='k', ls='--', lw=1)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'30_truck_height.{ext}', dpi=130)


if __name__ == '__main__':
    main()
