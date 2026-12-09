#!/usr/bin/env python3
"""Road-plane homography camera height: an along-track scale measurement for BA (road_height-1, 2026-11-23).

Why: on Track2 every estimator (DROID + depth prior D8, SIFT BA F1, learned BA) has the same +2.5-3 % local scale
excess at frames ~1425, 2625 and 3075 (outputs/cache/dev134-dev137): monocular scale is not pinned there, and loop /
revisit edges only tie the two passes to each other. The camera is rigidly mounted, so its height above the road
is constant; that gives an absolute local scale reference from the images alone (no LoGeR depth).

Measurement (frame pair k, j = k + S): road pixels of image k (rows ROWS, cols COLS, every PX px) are back-projected
onto the plane n_c . X = -h (n_c: the road normal in the camera frame, fixed because the car pitches with the road),
moved with the trajectory's relative pose (R_jk, t_jk) into frame j and sampled there. The NCC between the two
high-passed grey patches is maximised over h (log grid, 0.5 % steps, parabolic refinement). Since the homography
depends on t / h only, h_k (in trajectory units) / median(h) is the local along-track scale error of the trajectory.
Known-scale test (dev134 --test): +5 % injected over frames 1000-1400 -> measured +4.88 %, 0.00 % elsewhere.

For BA: target relative pose = the input relative pose with its translation scaled by H / h_k (H = median height),
used as a BetweenFactorPose3 whose noise is tight only on the camera-forward translation (tz):
sigma_tz = SIGMA_REL x |t| (SIGMA_REL = per-sample scatter of log h, estimated from the data: adjacent-sample
differences / sqrt 2); rotation and tx, ty effectively free. Huber-robust like the other edges.
"""
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

VERSION = 'road_height-1'
S, STEP = 4, 3
ROWS, COLS, PX = (600, 860), (360, 1080), 4
VMAX = 870                                  # image rows below this are the bonnet (Track1 875, Track2 870)
GRID = np.exp(np.linspace(-0.30, 0.30, 121))
MIN_PEAK = 0.5
FREE = 1.0                                  # sigma (rad / pose units x |t|) for the unconstrained components


class _C:
    T = ts = K = dist = rays = uv = n_c = data = None
    cache = {}


def _img(i):
    c = _C.cache
    if i not in c:
        if len(c) > 16:
            c.pop(next(iter(c)))
        g = cv2.imread(str(Path(_C.data) / 'images' / ('%s.jpg' % _C.ts[i])), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        c[i] = cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 8.0)
    return c[i]


def _project(Xc):
    z = Xc[:, 2]
    zs = np.where(z > 0.3, z, 1.0)
    x, y = Xc[:, 0] / zs, Xc[:, 1] / zs
    r2 = x * x + y * y
    f = 1 + _C.dist[0] * r2 + _C.dist[1] * r2 * r2
    u = _C.K[0, 0] * x * f + _C.K[0, 2]
    v = _C.K[1, 1] * y * f + _C.K[1, 2]
    ok = (z > 0.3) & (u > 2) & (u < 1437) & (v > 2) & (v < VMAX)
    return u.astype(np.float32), v.astype(np.float32), ok


def _curve(k, hs):
    T, j = _C.T, k + S
    A = _img(k)[_C.uv[:, 1].astype(int), _C.uv[:, 0].astype(int)]
    B = _img(j)
    den = -(_C.rays @ _C.n_c)
    good = den > 0.02
    Rjk = T[j, :3, :3].T @ T[k, :3, :3]
    tjk = T[j, :3, :3].T @ (T[k, :3, 3] - T[j, :3, 3])
    out = np.full(len(hs), np.nan)
    for q, h in enumerate(hs):
        u, v, ok = _project((_C.rays[good] * (h / den[good])[:, None]) @ Rjk.T + tjk)
        if ok.sum() < 2000:
            continue
        b = cv2.remap(B, u[:, None], v[:, None], cv2.INTER_LINEAR)[:, 0]
        a = A[good][ok] - A[good][ok].mean()
        bb = b[ok] - b[ok].mean()
        out[q] = (a @ bb) / (np.linalg.norm(a) * np.linalg.norm(bb) + 1e-9)
    return out


def _measure(args):
    k, h0 = args
    hs = h0 * GRID
    c = _curve(k, hs)
    if np.all(np.isnan(c)):
        return k, np.nan, np.nan
    i = int(np.nanargmax(c))
    if i in (0, len(hs) - 1) or np.isnan(c[i - 1]) or np.isnan(c[i + 1]):
        return k, np.nan, c[i]
    d = 0.5 * (c[i - 1] - c[i + 1]) / (c[i - 1] - 2 * c[i] + c[i + 1])
    return k, float(np.exp(np.log(hs[i]) + d * (np.log(GRID[1]) - np.log(GRID[0])))), float(c[i])


def measure(T, ts, data, calib, vmax=VMAX, workers=4, log=print):
    """Camera height per pair (k, k+S) in the units of T. calib: dict with cx, cy, k1, k2 (fx, fy from camera_info)."""
    global VMAX
    VMAX = vmax
    ci = json.loads((Path(data) / 'camera_info.json').read_text())
    _C.K = np.array([[ci['fx'], 0, calib['cx']], [0, ci['fy'], calib['cy']], [0, 0, 1.0]])
    _C.dist = np.array([calib['k1'], calib['k2'], 0, 0, 0.0])
    v, u = np.mgrid[ROWS[0]:ROWS[1]:PX, COLS[0]:COLS[1]:PX]
    _C.uv = np.c_[u.ravel(), v.ravel()].astype(np.float32)
    xy = cv2.undistortPoints(_C.uv[:, None], _C.K, _C.dist).reshape(-1, 2)
    _C.rays = np.c_[xy, np.ones(len(xy))]
    _C.T, _C.ts, _C.data, _C.cache = np.asarray(T), list(ts), str(data), {}
    up = -_C.T[:, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    n_c = np.einsum('nji,j->ni', _C.T[:, :3, :3], up).mean(0)
    _C.n_c = n_c / np.linalg.norm(n_c)
    sp = np.linalg.norm(_C.T[S:, :3, 3] - _C.T[:-S, :3, 3], axis=1)
    ks = np.arange(0, len(T) - S, STEP)
    ks = ks[sp[ks] > 0.4 * np.median(sp)]
    # rough height in these units: wide grid on ~40 frames
    hs = np.median(sp[ks]) * np.exp(np.linspace(np.log(0.05), np.log(5), 120))
    best = []
    for k in ks[::max(1, len(ks) // 40)]:
        c = _curve(int(k), hs)
        if not np.all(np.isnan(c)) and np.nanmax(c) > 0.3:
            best.append(hs[int(np.nanargmax(c))])
    h0 = float(np.median(best))
    with Pool(workers) as p:
        r = np.array(p.map(_measure, [(int(k), h0) for k in ks], chunksize=8), dtype=float)
    out = dict(k=r[:, 0].astype(np.int64), h=r[:, 1], peak=r[:, 2], h0=h0, n_c=_C.n_c)
    ok = np.isfinite(out['h']) & (out['peak'] > MIN_PEAK)
    log('road height: %d / %d pairs valid, h0 %.4f' % (ok.sum(), len(ks), h0))
    return out


def factors(T, m, gtsam, huber_k):
    """BetweenFactorPose3 inputs (i, j, Z, noise) from a measure() result, plus a summary dict."""
    k, h = m['k'], m['h']
    ok = np.isfinite(h) & (m['peak'] > MIN_PEAK)
    k, h = k[ok], h[ok]
    lh = np.log(h)
    adj = np.diff(k) <= 2 * STEP
    sig = float(1.4826 * np.median(np.abs(np.diff(lh)[adj] - np.median(np.diff(lh)[adj]))) / np.sqrt(2))
    H = float(np.median(h))
    out = []
    for kk, hh in zip(k, h):
        j = int(kk) + S
        Z = np.linalg.inv(T[kk]) @ T[j]
        L = float(np.linalg.norm(Z[:3, 3]))
        Z = Z.copy()
        Z[:3, 3] *= H / hh
        s = np.array([FREE, FREE, FREE, FREE * L, FREE * L, sig * L], dtype=np.float64)
        noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(huber_k),
                                               gtsam.noiseModel.Diagonal.Sigmas(s))
        out.append((int(kk), j, Z, noise))
    e = 100 * (lh - np.log(H))
    return out, dict(version=VERSION, pairs=int(len(out)), sigma_rel=sig, H=H, rows=list(ROWS), cols=list(COLS), S=S,
                     step=STEP, vmax=VMAX, min_peak=MIN_PEAK, err_p10_p90_pct=[float(np.percentile(e, 10)), float(np.percentile(e, 90))])
