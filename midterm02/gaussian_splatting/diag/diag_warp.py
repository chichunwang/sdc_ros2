#!/usr/bin/env python3
"""Diagnostic (CPU): are neighbouring poses photometrically consistent?

For sampled frames i and a neighbour j = i + gap: take LoGeR points of frame i (camera frame, ray-corrected like the
training init), move them into camera j with the fixed poses (T_j^-1 T_i), project with the self-calibrated K and
compare their colour in the undistorted image i with the colour sampled in the undistorted image j. Then search a
residual 2-D shift (+-12 px) of image j that minimises the error. With consistent poses (and roughly right LoGeR
depth) the best shift is ~0; a rotation error of theta shows up as a shift of about fx * theta pixels.

  docker/run.sh python3 diag/diag_warp.py [gaps] [blur]   # e.g. 1,3,8  or  -30,-100,-200 2
                                                    # -> outputs/cache/diag/warp_<gaps>[_blur].{json,png}
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import gsplat_scene as G  # noqa: E402

GAPS = tuple(int(g) for g in sys.argv[1].split(',')) if len(sys.argv) > 1 else (1, 3, 8)   # negative: camera behind
BLUR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0      # Gaussian blur sigma [px] of both images
N_FRAMES = 40
SHIFT = 16
MAX_PTS = 30000


def setup(track):
    cfg = G.TRACKS[track]
    data = G.M2 / cfg['data']
    p = dict(G.PARAMS, **cfg.get('params', {}), loger_undistort=True)
    ts, c2w = G.read_result(G.resolve(cfg['poses']))
    _, ref = G.read_result(G.resolve(cfg['metric_ref']))
    c2w = c2w.copy()
    c2w[:, :3, 3] *= G.umeyama_scale(c2w[:, :3, 3], ref[:, :3, 3])
    cal, _ = G.find_calibration(json.load(open(G.resolve(cfg['calib']))))
    K = np.array([[cal['fx'], 0, cal['cx']], [0, cal['fy'], cal['cy']], [0, 0, 1]], np.float64)
    cam = json.load(open(data / 'camera_info.json'))
    cam.update(k1=cal['k1'], k2=cal['k2'])
    w, h = int(cam['width']), int(cam['height'])
    maps = cv2.initUndistortRectifyMap(K, np.array([cal['k1'], cal['k2'], 0, 0, 0.]), None, K, (w, h), cv2.CV_32FC1)
    return data, p, ts, c2w, K, cam, w, h, maps


def img(data, t, maps):
    im = cv2.imread(str(data / 'images' / f'{t}.jpg'), cv2.IMREAD_COLOR)[..., ::-1]
    return cv2.remap(im, maps[0], maps[1], cv2.INTER_LINEAR).astype(np.float32) / 255.0


def pair(track, S, i, j, rng):
    data, p, ts, c2w, K, cam, w, h, maps = S
    mask = np.ones((h, w), bool)
    mask[int(h * 0.8):] = False                                  # drop the hood rows
    ui, vi, z, xyz, _ = G.loger_frame(data / 'raw_ply' / f'{ts[i]}.ply', K, cam, p, mask)
    keep = (z > 2) & (z < 40)
    sel = rng.permutation(np.nonzero(keep)[0])[:MAX_PTS]
    ui, vi, xyz = ui[sel], vi[sel], xyz[sel]
    Ii, Ij = img(data, ts[i], maps), img(data, ts[j], maps)
    gi = cv2.cvtColor(Ii, cv2.COLOR_RGB2GRAY)
    gj = cv2.cvtColor(Ij, cv2.COLOR_RGB2GRAY)
    if BLUR > 0:
        gi, gj = cv2.GaussianBlur(gi, (0, 0), BLUR), cv2.GaussianBlur(gj, (0, 0), BLUR)
    T = np.linalg.inv(c2w[j]) @ c2w[i]
    pj = xyz @ T[:3, :3].T + T[:3, 3]
    ok = pj[:, 2] > 0.5
    u = K[0, 0] * pj[:, 0] / pj[:, 2] + K[0, 2]
    v = K[1, 1] * pj[:, 1] / pj[:, 2] + K[1, 2]
    a = gi[vi, ui]
    best = (np.inf, 0, 0)
    err0 = None
    grid = {}
    for dy in range(-SHIFT, SHIFT + 1, 2):
        for dx in range(-SHIFT, SHIFT + 1, 2):
            uu, vv = u + dx, v + dy
            inside = ok & (uu >= 0) & (uu < w - 1) & (vv >= 0) & (vv < h * 0.8)
            if inside.sum() < 500:
                continue
            b = cv2.remap(gj, uu[inside].astype(np.float32)[:, None], vv[inside].astype(np.float32)[:, None],
                          cv2.INTER_LINEAR)[:, 0]
            aa = a[inside]
            # normalised cross-correlation error over all points (robust to exposure changes)
            e = 1 - np.corrcoef(aa, b)[0, 1]
            grid[(dx, dy)] = e
            if dx == 0 and dy == 0:
                err0 = e
            if e < best[0]:
                best = (e, dx, dy)
    if err0 is None or not np.isfinite(best[0]):
        return None
    return dict(i=int(i), j=int(j), baseline_m=float(np.linalg.norm(c2w[i, :3, 3] - c2w[j, :3, 3])), n_pts=int((ok & (u >= 0) & (u < w) & (v >= 0) & (v < h * 0.8)).sum()), err0=float(err0), err_best=float(best[0]), dx=best[1], dy=best[2],
                shift=float(np.hypot(best[1], best[2])))


def main():
    out = ROOT / 'outputs' / 'cache' / 'diag'
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    res = {}
    for track in ('01', '02'):
        S = setup(track)
        n = len(S[2])
        frames = np.linspace(20 + max(0, -min(GAPS)), n - max(0, max(GAPS)) - 20, N_FRAMES).astype(int)
        res[track] = {}
        for g in GAPS:
            rows = [r for r in (pair(track, S, i, i + g, rng) for i in frames) if r is not None]
            sh = np.array([r['shift'] for r in rows])
            res[track][g] = dict(n_pairs=len(rows), baseline_median_m=float(np.median([r['baseline_m'] for r in rows])), shift_median=float(np.median(sh)), shift_p90=float(np.percentile(sh, 90)),
                                 frac_shift_ge4=float((sh >= 4).mean()),
                                 ncc_err0_median=float(np.median([r['err0'] for r in rows])),
                                 ncc_err_best_median=float(np.median([r['err_best'] for r in rows])), rows=rows)
            print(track, g, {k: round(v, 3) for k, v in res[track][g].items() if k != 'rows'}, flush=True)
    fig, ax = plt.subplots(1, len(GAPS), figsize=(5 * len(GAPS), 4.2), sharey=True)
    for k, g in enumerate(GAPS):
        for track, c in (('01', 'tab:blue'), ('02', 'tab:red')):
            sh = [r['shift'] for r in res[track][g]['rows']]
            ax[k].hist(sh, bins=np.arange(0, 18, 2) - 0.5, histtype='step', lw=1.8, color=c,
                       label=f'Track{track}: median {np.median(sh):.1f} px')
        ax[k].set_title(f'frame i -> i+{g}')
        ax[k].set_xlabel('residual shift that best aligns the warp [px]')
        ax[k].legend()
        ax[k].grid(alpha=0.3)
    ax[0].set_ylabel('frame pairs')
    fig.suptitle('Photometric consistency of neighbouring fixed poses (LoGeR depth warp, NCC)')
    fig.tight_layout()
    tag = '_'.join(str(g) for g in GAPS) + (f'_blur{BLUR:g}' if BLUR else '')
    fig.savefig(out / f'warp_{tag}.png', dpi=110)
    json.dump(res, open(out / f'warp_{tag}.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
