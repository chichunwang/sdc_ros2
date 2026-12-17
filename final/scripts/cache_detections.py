#!/usr/bin/env python3
"""Run the 2D detector on every frame of every sequence and cache the raw boxes.

Each frame is detected independently (no temporal information), so caching is online-safe.
Cache: outputs/cache/det/<tag>/<seq>.json
The fixed tag yolo11x_1440_tta rebuilds the Track01 TTA cache for M02, S01 and S02.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mot.dataset import DATASETS, iter_frames, per_image_results, sequences  # noqa: E402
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
    tta = tag == 'yolo11x_1440_tta'
    if tta and (a.weights != 'yolo11x.pt' or a.imgsz != 1440 or a.conf != 0.05):
        ap.error('yolo11x_1440_tta requires --weights yolo11x.pt --imgsz 1440 --conf 0.05')
    det = None
    jobs = [('02', 'development'), ('02', 'test'), ('01', 'test')]
    for track, role in jobs:
        ds = DATASETS[track]
        for seq in sequences(ds, role):
            if tta and seq not in ('M02', 'S01', 'S02'):
                continue
            out = cache_path(ROOT / 'outputs/cache', tag, seq)
            if out.exists():
                print('skip', out)
                continue
            if det is None:
                det = Detector(a.weights, a.imgsz, a.conf)
                if tta:
                    # Match the original Track01 cache generator, including metadata.
                    det.kw['augment'] = True
                    det.config['augment'] = True
            t0 = time.time()
            stream = iter_frames(ds, role, only_seq=[seq])
            results = per_image_results(stream, lambda path, _: det(cv2.imread(str(path))))
            frames = {fr.id: boxes for fr, boxes in results}
            meta = dict(det.config, weights_sha256=det.weights_sha256, seq=seq, track=track, role=role,
                        columns=['x1', 'y1', 'x2', 'y2', 'score', 'coco_class'])
            save_cache(out, meta, frames)
            print('%s %d frames %.1fs -> %s' % (seq, len(frames), time.time() - t0, out))


if __name__ == '__main__':
    main()
