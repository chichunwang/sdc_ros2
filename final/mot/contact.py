"""Causal contact evidence for Track01. All box coordinates are raw image pixels."""
from dataclasses import dataclass

import cv2
import numpy as np

from .road_plane import ground_directions, marking_segments, rot_normal, _wrap


@dataclass(frozen=True)
class Contact:
    risk: float = 0.          # evidence strength, not a calibrated probability
    sigma_px: float = 0.      # additional bottom-row uncertainty
    shift_px: float = 0.      # positive down, geometry only
    pitch_deg: float = 0.     # local adjustment to the global plane
    cover: float = 0.
    road: float = 0.
    change: float = 0.
    paint: float = 0.
    flow_px: float = 0.


def shared_variance(slopes, sigma_px):
    """Diagonal upper bound on sigma^2 J J^T, J = d log(depth) / d bottom row.

    Adding the absolute off-diagonal terms to each diagonal makes the difference
    positive semidefinite. This avoids treating two views of one edge as independent.
    """
    total = sum(abs(v) for v in slopes.values())
    return {k: sigma_px ** 2 * abs(v) * total for k, v in slopes.items()}


def contact_cover(box, raw):
    """Union of nearer detections over the central half of the contact strip."""
    x1, y1, x2, y2 = box
    w = x2 - x1
    lo, hi = x1 + .25 * w, x2 - .25 * w
    mask = ((raw[:, 4] >= .25) & (raw[:, 1] <= y2 + 2) &
            (raw[:, 3] > y2 + max(3., .05 * (y2 - y1))) &
            (raw[:, 0] < hi) & (raw[:, 2] > lo))
    length, end = 0., lo
    for left, right in sorted(raw[mask][:, [0, 2]].tolist()):
        length += max(0., min(right, hi) - max(left, end))
        end = max(end, right)
    return float(length / max(1., hi - lo))


class LocalRoad:
    """A weak pitch constraint from nearby paint segments with known dominant directions.

    Roll stays fixed. Reproject each segment under small pitch perturbations and
    fit the pitch that brings its direction closer to the global family direction.
    """
    def __init__(self, background, calib, plane):
        self.fit = None
        self.calib = calib
        n, K = plane.normal(), calib.K
        bg = cv2.undistort(background, K, calib.D)
        lines = marking_segments(bg, n, K, horizon_margin=25.,
                                 bottom_frac=plane.info['bottom_frac'], tophat=plane.info['tophat'])
        if len(lines) < 6:
            return
        a, b = lines[:, :2], lines[:, 2:]
        l = np.cross(np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))])
        w = np.linalg.norm(a - b, axis=1)
        phi = ground_directions(K, n, l)
        dens = np.exp(-.5 * (_wrap(phi[:, None] - phi[None, :]) / np.radians(.5)) ** 2) @ w
        peak = phi[np.argmax(dens)]
        far = np.abs(_wrap(phi - peak)) > np.radians(20.)
        if not far.any():
            return
        peaks = np.array([peak, phi[np.argmax(np.where(far, dens, -1.))]])
        err = _wrap(phi[:, None] - peaks)
        family = np.argmin(abs(err), axis=1)
        r = err[np.arange(len(phi)), family]
        # A central difference in radians per degree of pitch.
        j = _wrap(ground_directions(K, rot_normal(n, .05, 0), l) -
                  ground_directions(K, rot_normal(n, -.05, 0), l)) / .1
        ok = (abs(r) < np.radians(2.)) & (abs(j) < np.radians(20.))
        self.fit = ((a[ok] + b[ok]) * .5, w[ok], r[ok], j[ok])

    def pitch(self, u, v, width):
        if self.fit is None:
            return 0.
        c = self.calib
        uv = cv2.undistortPoints(np.array([[[u, v]]], float), c.K, c.D, P=c.K)[0, 0]
        mid, lengths, r, j = self.fit
        # Require independent spatial support near the box. One long stripe is insufficient.
        radius = float(np.clip(2. * width, 80., 220.))
        dist = np.linalg.norm((mid - uv) * [1., 1.5], axis=1) / radius
        use = dist < 1.
        if use.sum() < 3 or np.linalg.norm(np.ptp(mid[use], axis=0)) < .3 * radius:
            return 0.
        weights = np.maximum(0., 1. - dist**2)**2 * np.minimum(lengths / 50., 2.)
        # A 0.1 degree prior around the global plane, 0.5 degree line-direction noise.
        delta = -(weights @ (r * j)) / (weights @ (j * j) + (np.radians(.5) / .1)**2)
        return float(np.clip(delta, -.2, .2))


def motion_bottom(previous, current, old, box):
    """Use only the last distinct image. Forward/backward LK rejects unstable points."""
    x1, y1, x2, y2 = old
    w, h = x2 - x1, y2 - y1
    x, y = int(x1 + .1*w), int(y1 + .1*h)
    roi = previous[y:int(y2 - .2*h), x:int(x2 - .1*w)]
    if min(roi.shape) < 5:
        return 0.
    pts = cv2.goodFeaturesToTrack(roi, 24, .02, 3)
    if pts is None or len(pts) < 5:
        return 0.
    pts += np.array([x, y], np.float32)
    opts = dict(winSize=(15, 15), maxLevel=2)
    q, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, pts, None, **opts)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(current, previous, q, None, **opts)
    keep = (ok.ravel() & valid.ravel()).astype(bool) & (np.linalg.norm((pts - back)[:, 0], axis=1) < 1.)
    delta = (q - pts)[keep, 0]
    if len(delta) < 5:
        return 0.
    dx, dy = np.median(delta, axis=0)
    if (np.median(np.linalg.norm(delta - [dx, dy], axis=1)) > 1.5 or
            abs((x1 + x2) * .5 + dx - (box[0] + box[2]) * .5) > .15*w or
            abs(y1 + dy - box[1]) > max(2., .04*h)):
        return 0.
    return float(y2 + dy - box[3])


class ContactEstimator:
    """Per-sequence state. Duplicate frames reuse evidence without advancing history."""
    def __init__(self, mode):
        self.mode = mode
        self.gray = self.background = self.local = self.paint = None
        self.recent = []
        self.cached = {}

    def begin(self, frame, plane, labels, static):
        if labels is None:
            raise ValueError('Missing contact segmentation')
        self.repeat = frame.duplicate
        if self.repeat:
            return
        self.labels = labels
        self.previous, self.gray = self.gray, None
        self.static = static and plane.background is not None
        if self.static or self.mode in ('flow', 'local'):
            self.gray = cv2.imread(str(frame.image_path), cv2.IMREAD_GRAYSCALE)
            if self.gray is None:
                raise FileNotFoundError(frame.image_path)
        if self.static and self.background is None:
            self.background = cv2.cvtColor(plane.background, cv2.COLOR_BGR2GRAY)
            if self.mode == 'local':
                self.local = LocalRoad(plane.background, frame.calib, plane)
                hsv = cv2.cvtColor(plane.background, cv2.COLOR_BGR2HSV)
                hue, sat, val = cv2.split(hsv)
                bright = cv2.morphologyEx(self.background, cv2.MORPH_TOPHAT, np.ones((41, 41), np.uint8))
                self.paint = (bright > 30) & (val > 145) & ((sat < 65) | ((hue >= 15) & (hue <= 38)))
        if self.static:
            # Robust exposure correction on a sparse image grid.
            offset = np.median(self.gray[::12, ::12].astype(float) - self.background[::12, ::12])
            self.change = cv2.absdiff(self.gray, cv2.add(self.background, float(offset))) > 24

    def observe(self, objs, raw, calib, border):
        keys = [(cls, tuple(box), rider) for cls, _, box, _, rider in objs]
        if self.repeat:
            return [self.cached.get(key) for key in keys]
        current, answers = [], []
        for cls, score, box, _, rider in objs:
            x1, y1, x2, y2 = map(float, box)
            w, h = x2 - x1, y2 - y1
            if (score < .25 or min(w, h) < 10 or calib.height-y2 < 6
                    or min(x1, y1, calib.width-x2, calib.height-y2) <= border
                    or (cls == 'Scooter' and not rider)):
                answers.append(None)
                continue
            u = (x1 + x2) / 2
            lo, hi = int(u - .25*w), int(u + .25*w) + 1
            bottom = int(round(y2))
            sy, sx = self.labels.shape[0] / calib.height, self.labels.shape[1] / calib.width
            patch = self.labels[int(bottom*sy):int((bottom+5)*sy)+1, int(lo*sx):int(hi*sx)+1]
            road = float(np.mean(patch == 0)) if patch.size else 0.
            cover = contact_cover(box, raw)
            changed = paint = pitch = 0.
            if self.static:
                below = np.s_[bottom+1:bottom+6, lo:hi]
                above = np.s_[bottom-5:bottom, lo:hi]
                changed = float(self.change[below].mean())
                # A foreground continuation is evidence only when the object also differs from the background.
                changed *= min(1., self.change[above].mean() * 2.)
                if self.local is not None:
                    marks = self.paint[below]
                    if marks.sum() >= max(5, .15 * marks.size):
                        paint = float(self.change[below][marks].mean())
                    pitch = self.local.pitch(u, y2, w)
            # Require corroboration. A missing road label alone cannot suppress a measurement.
            risk = max(cover * (1. - road), changed * (1. - road), paint * changed)
            risk = float(np.clip((risk - .2) / .8, 0., 1.))
            flow = shift = 0.
            if risk > 0 and self.mode in ('flow', 'local') and self.previous is not None:
                # Ambiguous or newly born boxes receive no extrapolation.
                candidates = [b for c, b in self.recent if c == cls and
                              abs((b[0]+b[2])*.5-u) < .45*w and abs(b[1]-y1) < .2*h and
                              .8*w <= b[2]-b[0] <= 1.25*w and .8*h <= b[3]-b[1] <= 1.25*h]
                if len(candidates) == 1:
                    flow = motion_bottom(self.previous, self.gray, candidates[0], box)
                    if 1. < flow <= .2*h:
                        shift = min(.5*flow, .05*h, 3.) * risk
            # Unexplained truncation up to 10% of height, capped at the contact strip width.
            sigma = risk * min(5., .10*h)
            if risk == 0 and road >= .5 and score >= .5:
                current.append((cls, tuple(map(float, box))))
            answers.append(Contact(risk, sigma, shift, pitch, cover, road, changed, paint, flow))
        self.recent = current
        self.cached = dict(zip(keys, answers))
        return answers
