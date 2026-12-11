#!/usr/bin/env python3
"""Run the 2D detector on every frame of every sequence and cache the raw boxes.

Each frame is detected independently (no temporal information), so caching is online-safe.
Cache: outputs/cache/det/<tag>/<seq>.json
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mot.dataset import DATASETS, iter_frames, sequences  # noqa: E402
from mot.detect import Detector, cache_path, save_cache  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='yolo11x.pt')
    ap.add_argument('--imgsz', type=int, default=1440)
    ap.add_argument('--conf', type=float, default=0.05)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    tag = a.tag or '%s_%d' % (Path(a.weights).stem, a.imgsz)
    det = Detector(a.weights, a.imgsz, a.conf)
    jobs = [('02', 'development'), ('02', 'test'), ('01', 'test')]
    for track, role in jobs:
        ds = DATASETS[track]
        for seq in sequences(ds, role):
            out = cache_path(ROOT / 'outputs/cache', tag, seq)
            if out.exists():
                print('skip', out)
                continue
            frames, t0 = {}, time.time()
            for fr in iter_frames(ds, role, only_seq=[seq]):
                frames[fr.id] = det(cv2.imread(str(fr.image_path)))
            meta = dict(det.config, weights_sha256=det.weights_sha256, seq=seq, track=track, role=role,
                        columns=['x1', 'y1', 'x2', 'y2', 'score', 'coco_class'])
            save_cache(out, meta, frames)
            print('%s %d frames %.1fs -> %s' % (seq, len(frames), time.time() - t0, out))


if __name__ == '__main__':
    main()
