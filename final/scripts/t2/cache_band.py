#!/usr/bin/env python3
"""Horizon-band second detector pass for Track02, cached raw (no merge) in full-image coordinates.

Far (small) vehicles live in a narrow band around the horizon; the band is cropped, upscaled by --zoom and detected
again. Each frame is detected independently (online-safe). Boxes cut by the band edges are dropped (the full pass
sees those objects whole). Merging with the full pass is done separately (scripts/t2/merge_band.py).

  python scripts/t2/cache_band.py [--y0 380 --y1 580 --zoom 2 --tag yolo11x_band2x_raw]
Cache: outputs/cache/det/<tag>/<seq>.json
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS, iter_frames, sequences  # noqa: E402
from mot.detect import Detector, cache_path, save_cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='yolo11x.pt')
    ap.add_argument('--y0', type=int, default=380)
    ap.add_argument('--y1', type=int, default=580)
    ap.add_argument('--zoom', type=float, default=2.0)
    ap.add_argument('--conf', type=float, default=0.05)
    ap.add_argument('--tag', default='yolo11x_band2x_raw')
    ap.add_argument('--track', default='02', help='dataset: 02 (dev + test) or 01 (test only)')
    a = ap.parse_args()
    det = Detector(a.weights, 1440, a.conf)
    roles = ('development', 'test') if a.track == '02' else ('test',)
    for role in roles:
        ds = DATASETS[a.track]
        for seq in sequences(ds, role):
            out = cache_path(ROOT / 'outputs/cache', a.tag, seq)
            if out.exists():
                print('skip', out)
                continue
            frames, t0 = {}, time.time()
            for fr in iter_frames(ds, role, only_seq=[seq]):
                im = cv2.imread(str(fr.image_path))
                crop = cv2.resize(im[a.y0:a.y1], None, fx=a.zoom, fy=a.zoom, interpolation=cv2.INTER_CUBIC)
                sub = det._predict(crop, imgsz=int(round(im.shape[1] * a.zoom / 32)) * 32)
                if len(sub):
                    sub[:, :4] /= a.zoom
                    sub[:, [1, 3]] += a.y0
                    sub = sub[(sub[:, 1] > a.y0 + 2) & (sub[:, 3] < a.y1 - 2)]
                frames[fr.id] = sub if len(sub) else np.zeros((0, 6))
            meta = dict(det.config, band=[a.y0, a.y1, a.zoom], pass_='band_only', weights_sha256=det.weights_sha256,
                        seq=seq, track=a.track, role=role, columns=['x1', 'y1', 'x2', 'y2', 'score', 'coco_class'])
            save_cache(out, meta, frames)
            print('%s %d frames %.1fs -> %s' % (seq, len(frames), time.time() - t0, out))


if __name__ == '__main__':
    main()
