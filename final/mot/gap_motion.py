"""Causal sparse 3D displacement for prediction-only releases, independent of association."""
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import inv_T, transform

MIN_POINTS = 6


@dataclass
class CloudFrame:
    frame: object
    depth: np.ndarray
    labels: np.ndarray
    _image: np.ndarray = None

    @property
    def image(self):
        if self._image is None:
            self._image = cv2.imread(str(self.frame.image_path), cv2.IMREAD_GRAYSCALE)
            if self._image is None:
                raise FileNotFoundError(self.frame.image_path)
        return self._image

    def corners(self, box):
        left, top, right, bottom = np.rint(box).astype(int)
        mask = np.zeros_like(self.image)
        mask[max(0, top):max(0, bottom), max(0, left):max(0, right)] = 255
        labels = cv2.resize(self.labels, self.image.shape[::-1], interpolation=cv2.INTER_NEAREST)
        mask[(labels < 11) | (labels > 18)] = 0
        return cv2.goodFeaturesToTrack(self.image, 60, .01, 4, mask=mask)

    def points(self, pixels):
        """Lift camera-axis depths at pixel centres into the sequence reference."""
        c = self.frame.calib
        h, w = self.depth.shape
        grid = (pixels + .5) * [w / c.width, h / c.height] - .5
        z = cv2.remap(self.depth.astype(np.float32, copy=False), grid.astype(np.float32).reshape(-1, 1, 2),
                      None, cv2.INTER_LINEAR).ravel()
        z[z <= 0.] = np.nan
        rays = cv2.undistortPoints(pixels.astype(float).reshape(-1, 1, 2), c.K, c.D).reshape(-1, 2)
        return transform(self.frame.T_ref_ego @ inv_T(c.T_cam_ego), np.c_[rays, np.ones(len(z))] * z[:, None])


def fused_offset(shifts, predicted, gate):
    """Return a horizontal correction. Never pull a prediction towards an incompatible surface."""
    shifts = shifts[np.isfinite(shifts).all(axis=1)]
    if len(shifts) < MIN_POINTS:
        return np.zeros(2)
    median = np.median(shifts, axis=0)
    innovation = median[:2] - predicted
    # Both cues depend on the same depth network. Blend without claiming an independent measurement.
    if np.linalg.norm(innovation) > gate or np.median(np.linalg.norm(shifts - median, axis=1)) > gate:
        return np.zeros(2)
    return .5 * innovation


class PointTrack:
    """Track the same surface samples from a single measured box across a short gap."""

    def __init__(self, start, box, xy, horizon=None):
        self.horizon = horizon
        self.steps = 0
        self.origin = xy.copy()
        self.pixels = start.corners(box)
        self.initial = None if self.pixels is None else start.points(self.pixels[:, 0])
        self.offset = np.zeros(2)

    def advance(self, previous, current, xy, gate):
        if current.frame.duplicate:
            return self.offset
        self.steps += 1

        def flow(a, b, p):
            q, ok, _ = cv2.calcOpticalFlowPyrLK(a.image, b.image, p, None, winSize=(15, 15), maxLevel=3)
            return q, ok.ravel().astype(bool)

        self.offset = np.zeros(2)
        if self.pixels is None or len(self.pixels) < MIN_POINTS:
            return self.offset
        q, forward = flow(previous, current, self.pixels)
        back, reverse = flow(current, previous, q)
        # Both passes only use the previous and current image. Never revise earlier releases.
        keep = forward & reverse & (np.linalg.norm((back - self.pixels)[:, 0], axis=1) <= 1.)
        self.pixels, self.initial = q[keep], self.initial[keep]
        if len(self.pixels) >= MIN_POINTS:
            shifts = current.points(self.pixels[:, 0]) - self.initial
            self.offset = fused_offset(shifts, xy - self.origin, gate)
            if self.horizon:
                # Increase the cloud weight n/(N+n) only as independent frames accumulate.
                # Keep the equal-weight ceiling of fused_offset at the coast horizon N.
                self.offset *= min(1., 2. * self.steps / (self.horizon + self.steps))
        return self.offset


class GapFusion:
    def __init__(self, ramp=False):
        self.ramp = ramp
        self.previous = None
        self.anchors = {}
        self.paths = {}

    def apply(self, frame, depth, labels, tracker, outputs):
        """Only modify current centres for live, coasting IDs. Missing releases break the chain."""
        if depth is None or labels is None:
            raise ValueError('Gap fusion requires per-frame depth and semantic labels')
        current = CloudFrame(frame, depth, labels)
        live = {t.out_id: t for t in tracker.tracks if t.out_id is not None}
        paths, anchors, result = {}, {}, []
        for output in outputs:
            tid, cls, *xyz = output
            tr = live[tid]
            centre = transform(frame.T_ref_ego, xyz)[0]
            if tr.tsu == 0 and tr.box is not None:
                anchors[tid] = (tr.box, centre[:2].copy())
            elif tr.tsu > 0:
                path = self.paths.get(tid)
                if path is None and tid in self.anchors:
                    horizon = tracker.cfg.coast_static if self.ramp else None
                    path = PointTrack(self.previous, *self.anchors[tid], horizon=horizon)
                if path is not None:
                    paths[tid] = path
                    offset = path.advance(self.previous, current, centre[:2], tracker.cfg.coast_rms)
                    if np.any(offset):
                        centre[:2] += offset
                        output = (tid, cls, *transform(inv_T(frame.T_ref_ego), centre)[0].tolist())
            result.append(output)
        self.previous, self.anchors, self.paths = current, anchors, paths
        return result
