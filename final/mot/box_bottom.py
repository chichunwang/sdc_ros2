"""Independent checks of a detection's bottom edge (moving ego, Track02; diagnostics and an optional fusion weight).

The ground cue intersects the ray through the box bottom with the road; the height cue divides a class height by
the box height. Both use the same bottom row y2, so an error of the bottom moves both depths the same way (a bottom
too high: both farther). This module measures y2 against two observations that do not come from the detector:

  seg   the body / road boundary of this frame's semantic map, column by column in the central 60 % of the box,
        left and right halves apart (a column counts only when a vehicle pixel sits directly on road, sidewalk or
        terrain, so another object below never gives a boundary)
  flow  the body bottom of the matching box in the previous distinct exposure, carried to this exposure by dense
        DIS flow (forward-backward checked): two rows inside the body give position and scale, and the bottom is
        extrapolated from them, so the road below the car never drives it

and the depth change of each cue for a bottom moved by +-1 px (same cue functions as lift).
Only the current and the previous distinct image are used.
"""
import cv2
import numpy as np

from .lift import _fusion, depth_cues, sample_depth

BODY = {'Car': (13, 14, 15), 'Scooter': (11, 12, 17, 18)}
GROUND = (0, 1, 9)          # road, sidewalk, terrain
FOREGROUND = (11, 12, 13, 14, 15, 16, 17, 18)


def _iou(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.


def seg_bottom(lab, box, cls):
    """Body / ground boundary rows (full-resolution label map) in the central 60 % of the box."""
    H, W = lab.shape
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    body = np.isin(lab, BODY[cls])
    ground = np.isin(lab, GROUND)
    cols = np.arange(int(np.ceil(x1 + .2 * w)), int(x2 - .2 * w) + 1, 2)
    cols = cols[(cols >= 0) & (cols < W)]
    lo, hi = max(int(y1 + .5 * h), 1), min(int(y2 + .3 * h) + 1, H - 2)
    rows = []
    for x in cols:
        b, g = body[lo:hi + 1, x], ground[lo + 1:hi + 2, x]
        edge = np.flatnonzero(b & g)
        if len(edge):
            r = lo + edge[-1]               # lowest body pixel sitting directly on the ground
            if body[max(r - 3, 0):r + 1, x].mean() >= .75:
                rows.append((x, r + 1.))    # boundary between the body pixel and the ground pixel
    out = dict(seg_cols=len(cols), seg_n=len(rows))
    if not rows:
        return out
    xs, ys = np.array(rows).T
    mid = .5 * (x1 + x2)
    out.update(seg_y=float(np.median(ys)), seg_frac=len(rows) / max(len(cols), 1),
               seg_left=float(np.median(ys[xs < mid])) if (xs < mid).any() else np.nan,
               seg_right=float(np.median(ys[xs >= mid])) if (xs >= mid).any() else np.nan)
    return out


def _sample(F, pts):
    """Flow vectors at integer-rounded points; nan outside."""
    H, W = F.shape[:2]
    xi, yi = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
    ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    out = np.full((len(pts), 2), np.nan)
    out[ok] = F[yi[ok], xi[ok]]
    return out


def flow_bottom(F_pc, F_cp, prev_box, box):
    """Previous body bottom carried to this exposure; None when the flow is unreliable."""
    px1, py1, px2, py2 = prev_box
    w, h = px2 - px1, py2 - py1
    xs = np.arange(np.ceil(px1 + .2 * w), px2 - .2 * w + 1, 2.)
    if len(xs) < 3 or h < 8:
        return None
    ya, yb = py2 - max(2., .08 * h), py2 - .3 * h
    res = {}
    for name, y in (('a', ya), ('b', yb)):
        p = np.column_stack((xs, np.full(len(xs), y)))
        f = _sample(F_pc, p)
        q = p + f
        back = _sample(F_cp, q)
        ok = np.isfinite(f).all(1) & np.isfinite(back).all(1)
        ok[ok] &= np.linalg.norm(f[ok] + back[ok], axis=1) < 1.
        res[name] = (q[ok], ok.sum())
    qa, na = res['a']
    qb, nb = res['b']
    if na < 3 or nb < 3:
        return None
    ra, rb = np.median(qa[:, 1]), np.median(qb[:, 1])
    scale = (ra - rb) / (ya - yb)
    if not .7 < scale < 1.4:
        return None
    mid = .5 * (box[0] + box[2])
    left, right = qa[qa[:, 0] < mid, 1], qa[qa[:, 0] >= mid, 1]
    off = scale * (py2 - ya)
    return dict(flow_y=float(ra + off), flow_scale=float(scale), flow_n=int(na),
                flow_left=float(np.median(left) + off) if len(left) else np.nan,
                flow_right=float(np.median(right) + off) if len(right) else np.nan)


def cue_sensitivity(m, calib, depth_map, lp):
    """Depth change (m per px) of each cue and of the fusion when the bottom row moves down by 1 px."""
    out = {}
    vals = {}
    for dy in (-1., 1.):
        b = (m.box[0], m.box[1], m.box[2], m.box[3] + dy)
        cues = depth_cues(calib, m.cls, b, sample_depth(depth_map, b) if 'net' in lp.use else np.nan, lp)
        for k in ('ground', 'height', 'net'):
            if not np.isfinite(m.cues.get(k, np.nan)):
                cues[k] = np.nan                # the lift dropped this cue (truck height, gate): keep it dropped
        cues = {k: v for k, v in cues.items() if k in ('ground', 'height', 'net')}
        vals[dy] = cues
        vals[dy]['fused'] = _fusion(cues, m.cls, lp)[0]
    for k in ('ground', 'height', 'net', 'fused'):
        out['s_' + k] = float((vals[1.][k] - vals[-1.][k]) / 2.) if np.isfinite(vals[1.][k]) and np.isfinite(
            vals[-1.][k]) else np.nan
    return out


def net_window(m, labels, boxes, k):
    """Share of target-class pixels in the net sampling window and whether a nearer box overlaps it."""
    H, W = labels.shape
    sy, sx = H / 928., W / 1440.
    x1, y1, x2, y2 = m.box
    w, h = x2 - x1, y2 - y1
    r0, r1 = int((y1 + .3 * h) * sy), int(np.ceil((y2 - .1 * h) * sy))
    c0, c1 = int((x1 + .25 * w) * sx), int(np.ceil((x2 - .25 * w) * sx))
    region = labels[max(r0, 0):max(r1, r0 + 1), max(c0, 0):max(c1, c0 + 1)]
    target = float(np.isin(region, BODY[m.cls]).mean()) if region.size else 0.
    win = (x1 + .25 * w, y1 + .3 * h, x2 - .25 * w, y2 - .1 * h)
    cover = any(j != k and b[3] > y2 + 2 and _iou(b, win) > 0 and min(b[2], win[2]) > max(b[0], win[0])
                and min(b[3], win[3]) > max(b[1], win[1]) for j, b in enumerate(boxes))
    return dict(net_target=target, net_fg=int(cover))


class BoxBottom:
    """Per-sequence state: the previous distinct image and its detection boxes."""

    def __init__(self):
        self.prev = None
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def frame(self, fr, labels, meas, depth_map, lp):
        calib = fr.calib
        H, W = calib.height, calib.width
        lab = cv2.resize(labels, (W, H), interpolation=cv2.INTER_NEAREST) if labels is not None else None
        boxes = [m.box for m in meas]
        F = None
        if not fr.duplicate:
            gray = cv2.imread(str(fr.image_path), cv2.IMREAD_GRAYSCALE)
            t = fr.camera_timestamp_ns * 1e-9
            if self.prev is not None and gray is not None and 0 < t - self.prev['t'] <= .3:
                F = (self._dis.calc(self.prev['gray'], gray, None), self._dis.calc(gray, self.prev['gray'], None))
        rows = []
        for k, m in enumerate(meas):
            x1, y1, x2, y2 = m.box
            u = .5 * (x1 + x2)
            row = dict(Id=fr.id, det=k, cls=m.cls, score=m.score, y2=y2, h=y2 - y1, zc=m.zc,
                       duplicate=int(fr.duplicate),
                       cut=int(y2 >= H - lp.border or x1 <= lp.border or x2 >= W - lp.border),
                       occluded=int(any(j != k and b[0] <= u <= b[2] and b[1] <= y2 < b[3] - 2
                                        for j, b in enumerate(boxes))))
            row.update(cue_sensitivity(m, calib, depth_map, lp))
            if lab is not None:
                row.update(seg_bottom(lab, m.box, m.cls))
                row.update(net_window(m, labels, boxes, k))
            if F is not None:
                best = None
                for cls, pb in self.prev['boxes']:
                    if cls != m.cls:
                        continue
                    px1, py1, px2, py2 = pb
                    pw, ph = px2 - px1, py2 - py1
                    c = np.column_stack((np.linspace(px1 + .3 * pw, px2 - .3 * pw, 5).repeat(5),
                                         np.tile(np.linspace(py1 + .3 * ph, py2 - .2 * ph, 5), 5)))
                    f = _sample(F[0], c)
                    if not np.isfinite(f).all(1).any():
                        continue
                    dx, dy = np.nanmedian(f, axis=0)
                    o = _iou((px1 + dx, py1 + dy, px2 + dx, py2 + dy), m.box)
                    if o >= .4 and (best is None or o > best[0]):
                        best = (o, pb)
                if best is not None:
                    fb = flow_bottom(F[0], F[1], best[1], m.box)
                    if fb is not None:
                        row.update(fb, flow_iou=best[0])
            rows.append(row)
        if not fr.duplicate and gray is not None:
            self.prev = dict(t=fr.camera_timestamp_ns * 1e-9, gray=gray, boxes=[(m.cls, m.box) for m in meas])
        return rows
