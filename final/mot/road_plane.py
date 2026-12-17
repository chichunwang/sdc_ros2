"""Online road-plane orientation for a static camera from painted road markings (Track01).

Why: the ground depth cue intersects the box-bottom ray with the plane z = -h_ground of the ego frame. When the parked
ego vehicle does not stand parallel to the road ahead, that plane is tilted against the real road and the ground cue is
biased by ~ z * dtheta / h (S02: ~1.2 deg, ground cue +22 % against the height and network cues at 20-40 m).

How (causal): the per-pixel median of the first `n_frames` distinct images (frames seen so far only), undistorted,
gives the road without traffic. White paint (bright, unsaturated, brighter than its neighbourhood) is turned into line
segments (OpenCV LSD). Lines that are parallel on the road meet at one vanishing point on the horizon; for a candidate
plane normal n the horizon is l ~ K^-T n, and each segment's ground direction is read off where its line meets l. The
normal within `max_tilt` of the assumed one that makes these directions most concentrated (length-weighted kernel
density, 0.5 deg) is kept. Roll is observable only with two distinct ground directions, so the estimate is used only
when the second direction peak (>= 20 deg from the first) carries at least `min_second_px` of segment length.
Until the estimate exists, or when it fails that test, the assumed plane is used. Distance to the plane (camera
height) is not changed.
"""
import cv2
import numpy as np


def rot_normal(n0, dpitch, droll):
    """Tilt n0 by dpitch about the camera x axis and droll about the camera z axis (degrees)."""
    a, b = np.radians(dpitch), np.radians(droll)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    rz = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    n = rz @ rx @ np.asarray(n0, float)
    return n / np.linalg.norm(n)


def horizon_row(K, n, u):
    line = np.linalg.inv(K).T @ n
    return -(line[0] * u + line[2]) / line[1]


def ground_directions(K, n, lines):
    """Ground-plane direction angle (mod pi) of each image line under the plane normal n (camera frame)."""
    kinv = np.linalg.inv(K)
    vp = np.cross(lines, kinv.T @ n)
    d = (kinv @ vp.T).T
    e1 = np.cross(n, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return np.mod(np.arctan2(d @ e2, d @ e1), np.pi)


def _wrap(dp):
    return np.mod(dp + np.pi / 2, np.pi) - np.pi / 2


def sharpness(phi, w, sig=np.radians(0.5)):
    dp = _wrap(phi[:, None] - phi[None, :])
    return float((w[:, None] * w[None, :] * np.exp(-0.5 * (dp / sig) ** 2)).sum() / (w.sum() ** 2))


def direction_peaks(phi, w, sig=np.radians(0.5), sep=np.radians(20.0), band=np.radians(1.0)):
    """Segment length within +-band of the densest direction and of the densest one at least `sep` away from it."""
    dens = (w[None, :] * np.exp(-0.5 * (_wrap(phi[:, None] - phi[None, :]) / sig) ** 2)).sum(1)
    i = int(np.argmax(dens))
    far = np.abs(_wrap(phi - phi[i])) >= sep
    first = float(w[np.abs(_wrap(phi - phi[i])) <= band].sum())
    if not far.any():
        return first, 0.0
    j = np.flatnonzero(far)[int(np.argmax(dens[far]))]
    return first, float(w[np.abs(_wrap(phi - phi[j])) <= band].sum())


def marking_segments(img, n0, K, min_len=25.0, horizon_margin=90.0, bottom_frac=0.95, tophat=41):
    """White road-paint line segments (x1, y1, x2, y2) below the assumed horizon, in undistorted pixels."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (tophat, tophat)))
    white = ((hsv[..., 2] > 150) & (hsv[..., 1] < 60) & (top > 35)).astype(np.uint8) * 255
    h, w = gray.shape
    row0 = max(horizon_row(K, n0, 0.0), horizon_row(K, n0, w - 1.0)) + horizon_margin
    row1 = bottom_frac * h
    white[:int(row0) - 50] = 0
    white[int(row1) + 20:] = 0
    segs = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(cv2.GaussianBlur(white, (3, 3), 0))[0]
    if segs is None:
        return np.zeros((0, 4))
    s = segs[:, 0].astype(float)
    keep = (np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]) >= min_len)
    keep &= (np.minimum(s[:, 1], s[:, 3]) >= row0) & (np.maximum(s[:, 1], s[:, 3]) < row1)
    return s[keep]


def estimate_normal(segs, K, n0, max_tilt=4.0, coarse=0.1, fine=0.01):
    """Plane normal (camera frame, pointing up) that best aligns the segments' ground directions; returns
    (n, dpitch, droll, sharpness_assumed, sharpness_best, first_px, second_px)."""
    a = np.c_[segs[:, :2], np.ones(len(segs))]
    b = np.c_[segs[:, 2:], np.ones(len(segs))]
    lines = np.cross(a, b)
    w = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    best = (-1.0, 0.0, 0.0)
    grid = np.round(np.arange(-max_tilt, max_tilt + 1e-9, coarse), 6)
    for dp in grid:
        for dr in grid:
            sc = sharpness(ground_directions(K, rot_normal(n0, dp, dr), lines), w)
            if sc > best[0]:
                best = (sc, dp, dr)
    _, bp, br = best
    sub = np.round(np.arange(-coarse, coarse + 1e-9, fine), 6)
    for dp in bp + sub:
        for dr in br + sub:
            sc = sharpness(ground_directions(K, rot_normal(n0, dp, dr), lines), w)
            if sc > best[0]:
                best = (sc, dp, dr)
    n = rot_normal(n0, best[1], best[2])
    first, second = direction_peaks(ground_directions(K, n, lines), w)
    return n, best[1], best[2], sharpness(ground_directions(K, n0, lines), w), best[0], first, second


def _norm_lines(lines):
    return lines / np.linalg.norm(lines[:, :2], axis=1, keepdims=True)


def two_family_normal(segs, K, n_coarse, band=2.0):
    """Closed-form refinement with two perpendicular ground directions (crosswalk stripes vs. stop / box lines).

    Segments within +-band deg of the two direction peaks of the coarse plane form families A and B. A is the family
    whose vanishing point is nearer the image (well-conditioned least-squares intersection). Perpendicular ground
    directions satisfy (K^-1 a).(K^-1 b) = 0, so b lies on the line c = K^-T K^-1 a; b is the point on c that best fits
    the B lines. The horizon is a x b. Returns (n, info) or (None, info).
    """
    a_h = np.c_[segs[:, :2], np.ones(len(segs))]
    b_h = np.c_[segs[:, 2:], np.ones(len(segs))]
    lines = _norm_lines(np.cross(a_h, b_h))
    w = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    phi = ground_directions(K, n_coarse, lines)
    sig = np.radians(0.5)
    dens = (w[None, :] * np.exp(-0.5 * (_wrap(phi[:, None] - phi[None, :]) / sig) ** 2)).sum(1)
    i = int(np.argmax(dens))
    far = np.abs(_wrap(phi - phi[i])) >= np.radians(20.0)
    if not far.any():
        return None, dict(reason='one_family')
    j = np.flatnonzero(far)[int(np.argmax(dens[far]))]
    fam = [np.abs(_wrap(phi - phi[k])) <= np.radians(band) for k in (i, j)]
    if min(f.sum() for f in fam) < 3:
        return None, dict(reason='small_family')
    vps = []
    for f in fam:
        v = np.linalg.svd(lines[f] * w[f, None])[2][-1]
        vps.append(v / np.linalg.norm(v))
    # A: the family whose free vanishing point is nearer the principal point
    dist = [np.hypot(*(v[:2] / v[2] - K[:2, 2])) if abs(v[2]) > 1e-12 else np.inf for v in vps]
    ia = int(np.argmin(dist))
    fa, fb = fam[ia], fam[1 - ia]
    a = vps[ia]
    kinv = np.linalg.inv(K)
    c = kinv.T @ (kinv @ a)                       # b . c = 0  <=>  (K^-1 a) . (K^-1 b) = 0
    N = np.linalg.svd(c[None, :])[2][1:].T        # 3 x 2 basis of the points on c
    y = np.linalg.svd((lines[fb] * w[fb, None]) @ N)[2][-1]
    b = N @ y
    n = K.T @ np.cross(a, b)
    n /= np.linalg.norm(n)
    if n @ n_coarse < 0:
        n = -n
    resid_b = float(np.degrees(np.median(np.abs(np.arcsin(np.clip((lines[fb] @ (b / np.linalg.norm(b))), -1, 1))))))
    return n, dict(n_a=int(fa.sum()), n_b=int(fb.sum()), px_a=float(w[fa].sum()), px_b=float(w[fb].sum()),
                   free_b=[float(v) for v in vps[1 - ia]], b=[float(v) for v in b], resid_b=resid_b)


class RoadPlane:
    """Per-sequence state. push() every static frame in time order; normal() is None until the estimate exists.

    fallback=(tophat, bottom_frac): a second segment pass used only when the first one is not accepted. A thick stop
    line close to the camera (S01: ~45 px tall) is wider than the default top-hat window and sits near the hood, so the
    first pass removes it; the fallback pass keeps it and can supply the second road direction.
    """

    def __init__(self, n_frames=30, max_tilt=4.0, min_second_px=1000.0, min_len=25.0, bottom_frac=0.95,
                 tophat=41, fallback=None):
        self.n_frames, self.max_tilt, self.min_second_px, self.min_len = n_frames, max_tilt, min_second_px, min_len
        self.passes = [(tophat, bottom_frac)] + ([tuple(fallback)] if fallback else [])
        self.images = []
        self.background = None
        self.n = None
        self.info = None

    def push(self, image_path, calib, duplicate=False):
        if self.info is not None:
            return
        if not duplicate:
            self.images.append(cv2.imread(str(image_path)))
        if len(self.images) < self.n_frames:
            return
        bg = np.median(np.stack(self.images), axis=0).astype(np.uint8)
        self.images = []
        self.background = bg  # Raw pixels for contact tests, before line fitting in rectified coordinates.
        bg = cv2.undistort(bg, calib.K, calib.D)
        n0 = calib.T_cam_ego[:3, :3] @ np.array([0.0, 0.0, 1.0])
        tried = []
        for k, (tophat, bottom) in enumerate(self.passes):
            n, info = self._estimate(bg, calib, n0, int(tophat), float(bottom))
            info['pass'] = k
            info['tophat'], info['bottom_frac'] = int(tophat), float(bottom)
            tried.append(info)
            if n is not None:
                break
        self.info = dict(tried[-1])
        if len(tried) > 1:
            self.info['earlier'] = [{q: t[q] for q in ('pass', 'status', 'n_segments', 'second_px') if q in t}
                                    for t in tried[:-1]]
        self.n = n

    def _estimate(self, bg, calib, n0, tophat, bottom):
        segs = marking_segments(bg, n0, calib.K, min_len=self.min_len, bottom_frac=bottom, tophat=tophat)
        if len(segs) < 10:
            return None, dict(status='few_segments', n_segments=int(len(segs)))
        n_c, dp, dr, s0, s1, first, second = estimate_normal(segs, calib.K, n0, self.max_tilt)
        ok = second >= self.min_second_px and max(abs(dp), abs(dr)) < self.max_tilt - 1e-6
        n, ref = two_family_normal(segs, calib.K, n_c) if ok else (None, dict(reason='gate'))
        if n is None:
            ok, n = False, n_c
        else:
            tilt = np.degrees(np.arccos(np.clip(n @ n0, -1.0, 1.0)))
            ok = tilt < self.max_tilt
        p0 = np.degrees(np.arcsin(-n0[2])); r0 = np.degrees(np.arctan2(n0[0], -n0[1]))
        dp = float(np.degrees(np.arcsin(-n[2])) - p0); dr = float(np.degrees(np.arctan2(n[0], -n[1])) - r0)
        info = dict(status='used' if ok else 'rejected', n_segments=int(len(segs)), dpitch=float(dp),
                    droll=float(dr), sharp_assumed=s0, sharp_best=s1, first_px=first, second_px=second,
                    normal=[float(v) for v in n], refine=ref)
        return (n if ok else None), info

    def normal(self):
        return self.n
