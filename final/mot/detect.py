"""Per-frame 2D detection with a pretrained COCO detector (ultralytics YOLO).

Each image is processed on its own, so the result for frame t depends only on frame t
(caching the results does not break online processing). Raw COCO boxes are kept; the mapping
to Car / Scooter and the rider merge happen later in `mot/lift.py`.
"""
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

# COCO ids we keep: person, bicycle, car, motorcycle, bus, truck
COCO_KEEP = (0, 1, 2, 3, 5, 7)
COCO_NAME = {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
WEIGHT_DIR = Path(os.environ.get('YOLO_CONFIG_DIR', 'outputs/cache/ultralytics'))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


class Detector:
    def __init__(self, weights='yolo11x.pt', imgsz=1440, conf=0.05, iou=0.6, device=0, band=None):
        from ultralytics import YOLO
        cwd = os.getcwd()
        WEIGHT_DIR.mkdir(parents=True, exist_ok=True)
        os.chdir(WEIGHT_DIR)          # ultralytics downloads official weights into the cwd
        try:
            self.model = YOLO(weights)
        finally:
            os.chdir(cwd)
        self.weights_path = str(WEIGHT_DIR / weights)
        self.weights_sha256 = sha256(self.weights_path)
        self.kw = dict(imgsz=imgsz, conf=conf, iou=iou, classes=list(COCO_KEEP), device=device,
                       verbose=False)
        self.band = band          # (y0, y1, zoom) horizon band for a second, upscaled pass
        self.config = dict(weights=weights, imgsz=imgsz, conf=conf, iou=iou, band=band)

    def _predict(self, image_bgr, **over):
        kw = dict(self.kw, **over)
        b = self.model.predict(image_bgr, **kw)[0].boxes
        if len(b) == 0:
            return np.zeros((0, 6))
        return np.hstack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                          b.cls.cpu().numpy()[:, None]])

    def __call__(self, image_bgr):
        """Return an (n, 6) array: x1, y1, x2, y2, score, coco_class."""
        full = self._predict(image_bgr)
        if not self.band:
            return full
        # second pass on the horizon band, upscaled: far (small) vehicles live there
        y0, y1, zoom = self.band
        crop = image_bgr[y0:y1]
        crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        sub = self._predict(crop, imgsz=int(round(image_bgr.shape[1] * zoom / 32)) * 32)
        if len(sub):
            sub[:, :4] /= zoom
            sub[:, [1, 3]] += y0
            # drop boxes cut by the band edges (the full pass sees those objects whole)
            keep = (sub[:, 1] > y0 + 2) & (sub[:, 3] < y1 - 2)
            sub = sub[keep]
        return merge_nms(np.vstack([full, sub]), iou=0.6)


def merge_nms(D, iou=0.6):
    """Class-aware greedy NMS over the union of several passes (keeps the highest score)."""
    if len(D) == 0:
        return D
    D = D[np.argsort(-D[:, 4])]
    keep = []
    for d in D:
        ok = True
        for k in keep:
            if k[5] != d[5]:
                continue
            ix = max(0.0, min(d[2], k[2]) - max(d[0], k[0]))
            iy = max(0.0, min(d[3], k[3]) - max(d[1], k[1]))
            inter = ix * iy
            u = (d[2] - d[0]) * (d[3] - d[1]) + (k[2] - k[0]) * (k[3] - k[1]) - inter
            if u > 0 and inter / u >= iou:
                ok = False
                break
        if ok:
            keep.append(d)
    return np.array(keep)


def cache_path(cache_root, tag, seq):
    return Path(cache_root) / 'det' / tag / ('%s.json' % seq)


def save_cache(path, meta, frames):
    """frames: dict frame_id -> (n,6) array."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(meta=meta, frames={k: np.round(v, 2).tolist() for k, v in frames.items()})
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def load_cache(path):
    data = json.loads(Path(path).read_text())
    return data['meta'], {k: np.asarray(v, dtype=float).reshape(-1, 6) for k, v in data['frames'].items()}
