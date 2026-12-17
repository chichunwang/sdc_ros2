"""Frame-local detector fusion, mask depth and deep appearance cues for Track01."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detect import sha256
from .lift import COCO_TO_CLS, SCOOTER, _iou

ROOT = Path(__file__).resolve().parents[1] / 'outputs/cache/track01_vision'


def vision_kind(cfg):
    if cfg.tracker.reid:
        return 'dino'
    if cfg.fusion or cfg.instance_depth:
        return 'mask'
    return None


class VisionCache:
    """Verify and read only the current frame. Manifests do not contain trajectory statistics."""

    def __init__(self, kind, seq, root=ROOT):
        self.folder = root / kind / seq
        manifest = json.loads((self.folder / 'manifest.json').read_text())
        if manifest['meta']['model'] != kind or manifest['meta']['seq'] != seq:
            raise ValueError('Wrong vision cache')
        self.hashes = manifest['files']

    def read(self, frame):
        path = self.folder / (frame.id + '.npz')
        if sha256(path) != self.hashes[frame.id]:
            raise ValueError(f'Corrupt vision cache for {frame.id}')
        with np.load(path, allow_pickle=False) as z:
            if str(z['image_sha']) != frame.image_sha256:
                raise ValueError(f'Image mismatch for {frame.id}')
            return {k: z[k] for k in z.files if k != 'image_sha'}


def supplement(raw, second, low, high, mode):
    """Add independent proposals as rescue measurements. Do not spawn from a single extra model."""
    out = list(raw.copy())
    for b in second:
        if mode == 3 and int(b[5]) not in (1, 3):
            continue
        if b[4] < .75 or int(b[5]) not in COCO_TO_CLS:
            continue
        b = b.astype(float)
        matches = [(_iou(b, a), i) for i, a in enumerate(out) if int(a[5]) in (1, 2, 3, 5, 7)]
        overlap, j = max(matches, default=(0., -1))
        if overlap >= .3:
            if overlap >= .5 and int(out[j][5]) == int(b[5]) and out[j][4] < low:
                out[j][4] = (low + high) / 2
            continue
        if mode != 2 or b[4] < .9:
            b[4] = (low + high) / 2
        else:
            b[4] = high
        out.append(b)
    return np.asarray(out, dtype=float).reshape(-1, 6)


def instance_sampler(cache, depth, calib, fraction, scooter_depth=None):
    """Use a matching vehicle mask in the ordinary depth patch, preserving the original box geometry."""
    boxes = cache['boxes']
    bits = cache['bits']
    rect = np.rint(boxes[:, :4]).astype(int)
    sizes = np.prod(rect[:, 2:] - rect[:, :2], axis=1)
    offsets = np.r_[0, np.cumsum((sizes + 7) // 8)]
    if offsets[-1] != len(bits):
        raise ValueError('Invalid packed instance masks')
    dh, dw = depth.shape

    def sample(objects):
        costs = np.zeros((len(objects), len(boxes)))
        for i, (cls, _, box, _, _) in enumerate(objects):
            for j, b in enumerate(boxes):
                if b[4] >= .5 and COCO_TO_CLS.get(int(b[5])) == cls:
                    ov = _iou(box, b)
                    if ov >= .4:
                        costs[i, j] = ov
        result = {}
        for i, j in zip(*linear_sum_assignment(-costs)):
            if not costs[i, j]:
                continue
            l, t, r, b = rect[j]
            mask = np.unpackbits(bits[offsets[j]:offsets[j+1]], count=int(sizes[j])).reshape(b-t, r-l)
            x1, y1, x2, y2 = objects[i][2]
            x, y = x2 - x1, y2 - y1
            xs = np.arange(max(0, int((x1 + .25*x) * dw / calib.width)),
                           min(dw, int(np.ceil((x2 - .25*x) * dw / calib.width))))
            ys = np.arange(max(0, int((y1 + .30*y) * dh / calib.height)),
                           min(dh, int(np.ceil((y2 - .10*y) * dh / calib.height))))
            if not xs.size or not ys.size:
                continue
            u = ((xs + .5) * calib.width / dw).astype(int) - l
            v = ((ys + .5) * calib.height / dh).astype(int) - t
            good = ((u >= 0) & (u < r-l))[None, :] & ((v >= 0) & (v < b-t))[:, None]
            good &= mask[np.ix_(v.clip(0, b-t-1), u.clip(0, r-l-1))] != 0
            source = scooter_depth if objects[i][0] == SCOOTER and scooter_depth is not None else depth
            patch = source[np.ix_(ys, xs)]
            good &= np.isfinite(patch) & (patch > 0)
            if good.sum() >= 6 and good.mean() >= fraction:
                result[i] = float(np.median(patch[good]))
        return result
    return sample


def descriptors(cache):
    """Use the original merged box as a stable key even if some lifts failed."""
    return {tuple(box): vec.astype(float) for box, vec in zip(cache['boxes'], cache['emb'], strict=True)}


def update_descriptor(track, embedding):
    if embedding is None:
        return
    feature = embedding if track.appearance is None else .8 * track.appearance + .2 * embedding
    track.appearance = feature / max(float(np.linalg.norm(feature)), 1.e-8)


def reid_cost(cost, tracks, detections, mode, threshold, *, car_veto=False):
    """Reject incompatible returns after gaps and rank ambiguous matches within geometric gates."""
    finite = np.isfinite(cost)
    rows, cols = finite.sum(axis=1), finite.sum(axis=0)
    for i, j in zip(*finite.nonzero()):
        track, emb = tracks[i], detections[j]
        if car_veto and (track.cls != 'Car' or track.tsu < 2):
            continue
        if track.appearance is None or emb is None:
            continue
        similarity = float(np.clip(track.appearance @ emb, -1., 1.))
        if track.tsu >= 2 and similarity < threshold:
            cost[i, j] = np.inf
        elif not car_veto and (rows[i] > 1 or cols[j] > 1):
            cost[i, j] += (.25 if mode == 'iou' else 4.) * (1. - similarity)
