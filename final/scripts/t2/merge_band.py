#!/usr/bin/env python3
"""Merge the cached full-frame pass with the cached horizon-band pass into a new detection tag (per frame, online-safe).

Every full-pass box is kept unchanged. A band box is ADDED only when no full-pass box of the same COCO class overlaps
it (IoU >= --iou) or contains its centre, i.e. only objects the full pass missed. (The earlier band experiment ran a
plain NMS over the union: slightly offset duplicates of the same small object survived the 0.6 IoU threshold and
became extra tracks, FP > 600.) Optionally only band boxes up to --max-h px high (far objects) are added.

  python scripts/t2/merge_band.py --full yolo11x_1440 --band yolo11x_band2x_raw --tag yolo11x_1440_band2x
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mot.detect import cache_path, load_cache, save_cache  # noqa: E402


def iou(a, B):
    ix = np.clip(np.minimum(a[2], B[:, 2]) - np.maximum(a[0], B[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[3], B[:, 3]) - np.maximum(a[1], B[:, 1]), 0, None)
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter
    return inter / np.maximum(u, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--full', default='yolo11x_1440')
    ap.add_argument('--band', default='yolo11x_band2x_raw')
    ap.add_argument('--tag', default='yolo11x_1440_band2x')
    ap.add_argument('--iou', type=float, default=0.3)
    ap.add_argument('--max-h', type=float, default=0.0, help='only add band boxes up to this height (px); 0 = all')
    ap.add_argument('--seqs', default='M02,M01,M03,M04', help='comma list, e.g. M02,S01,S02 for Track01')
    a = ap.parse_args()
    root = ROOT / 'outputs/cache'
    for seq in a.seqs.split(','):
        meta_f, F = load_cache(cache_path(root, a.full, seq))
        meta_b, B = load_cache(cache_path(root, a.band, seq))
        out, added = {}, 0
        for fid, full in F.items():
            full = np.asarray(full, float).reshape(-1, 6)
            band = np.asarray(B.get(fid, np.zeros((0, 6))), float).reshape(-1, 6)
            extra = []
            for b in band:
                if a.max_h > 0 and b[3] - b[1] > a.max_h:
                    continue
                same = full[full[:, 5] == b[5]]
                if len(same):
                    cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
                    inside = (same[:, 0] <= cx) & (cx <= same[:, 2]) & (same[:, 1] <= cy) & (cy <= same[:, 3])
                    if inside.any() or (iou(b, same) >= a.iou).any():
                        continue
                extra.append(b)
            added += len(extra)
            out[fid] = np.vstack([full] + [np.array(extra)]) if extra else full
        meta = dict(meta_f, merged_from=[a.full, a.band], band=meta_b.get('band'), merge='add-only iou<%.2f, centre '
                    'outside, max_h %.0f' % (a.iou, a.max_h))
        save_cache(cache_path(root, a.tag, seq), meta, out)
        print(seq, len(out), 'frames, band boxes added', added)


if __name__ == '__main__':
    main()
