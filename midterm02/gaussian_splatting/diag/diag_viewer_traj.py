#!/usr/bin/env python3
"""Diagnostic (GPU): does the trajectory line of the viewer (scripts/gsplat_viewer.py) sit where it should?

The viewer shows the splat render as a flat background image and draws the trajectory with three.js on top. Without
a depth map the line is never hidden, so a stretch behind a building or a tree is still drawn over it. Per
diag_topdown place this draws the camera path (every frame, coloured start -> end) on an oblique (30 m back, 25 m up)
and a bird's-eye (60 m) render, (a) like the old viewer (always on top) and (b) depth-tested against the rendered
expected depth like viser does with set_background_image(depth=...). Also reports how far the path is above the
rendered road surface (rendered depth straight down from 2 m above each camera).

  docker/run.sh python3 diag/diag_viewer_traj.py outputs/run/<run>
      -> outputs/cache/diag/viewer_traj_<run>/{place_*.jpg, stats.json}
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'diag'))
import gsplat_scene as G  # noqa: E402
from gsplat_route_crop import camera_height  # noqa: E402
from diag_topdown import look, rend, to8, label, dev  # noqa: E402


def colours(n):
    t = np.linspace(0, 1, n)
    return (np.stack([255 * t, 80 + 0 * t, 255 * (1 - t)], 1)).astype(np.uint8)       # blue (start) -> red (end)


def draw_path(img, P, c2w_v, K, depth=None, margin=0.3):
    """Polyline of world points P on img (RGB uint8) seen by camera c2w_v; segments behind the rendered depth hidden."""
    w2c = np.linalg.inv(c2w_v)
    X = P @ w2c[:3, :3].T + w2c[:3, 3]
    z = X[:, 2]
    uv = (X @ K.T)[:, :2] / np.maximum(z[:, None], 1e-6)
    col = colours(len(P))
    out = img.copy()
    h, w = img.shape[:2]
    shown = 0
    for k in range(len(P) - 1):
        if z[k] <= 0.1 or z[k + 1] <= 0.1:
            continue
        a, b = uv[k], uv[k + 1]
        if depth is not None:
            m = (a + b) / 2
            u, v = int(m[0]), int(m[1])
            if 0 <= u < w and 0 <= v < h and (z[k] + z[k + 1]) / 2 > depth[v, u] + margin:
                continue
        shown += 1
        cv2.line(out, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), tuple(int(c) for c in col[k]), 2, cv2.LINE_AA)
    return out, shown


def main():
    run = Path(sys.argv[1])
    run = run if run.is_absolute() else ROOT / run
    out = ROOT / 'outputs' / 'cache' / 'diag' / f'viewer_traj_{run.name}'
    out.mkdir(parents=True, exist_ok=True)
    ti = json.load(open(run / 'test_info.json'))
    ck = torch.load(run / 'ckpt.pt', map_location=dev, weights_only=False)
    p = {**G.PARAMS, **G.TRACKS[ck['track']].get('params', {}), **ck['params']}
    sp = {k: v.detach() for k, v in ck['splats'].items()}
    sh, bg, aa = p['sh_degree'], ck['bg'], p.get('antialiased', False)
    prm = ti['parameters']
    data = G.M2 / prm['track']['data']
    ts, c2w = G.read_result(G.resolve(prm['track']['poses']))
    c2w = c2w.copy()
    c2w[:, :3, 3] *= prm['pose_scale_to_metres']
    n = len(ts)
    cal = prm['calibration']
    K = np.array([[cal['fx'], 0, cal['cx']], [0, cal['fy'], cal['cy']], [0, 0, 1]], np.float64)
    cam = json.load(open(data / 'camera_info.json'))
    W, H = int(cam['width']), int(cam['height'])
    C = c2w[:, :3, 3]
    hcam = camera_height(ti, run)
    s2 = 0.4
    w2, h2 = int(W * s2) // 2 * 2, int(H * s2) // 2 * 2
    K2 = K.copy()
    K2[:2] *= s2
    K2t = torch.tensor(K2, dtype=torch.float32, device=dev)
    ups, fwds, rights = G.route_frames(c2w)

    # height of the path above the rendered surface: look straight down from 2 m above every 10th camera
    hs = []
    Kd = torch.tensor([[50.0, 0, 32], [0, 50.0, 32], [0, 0, 1]], device=dev)
    with torch.no_grad():
        for i in range(0, n, 10):
            up, f, right = ups[i], fwds[i], rights[i]
            v = look(C[i] + 2.0 * up, -up, right)
            d, a, _ = rend(sp, v, Kd, 64, 64, sh, bg, aa, mode='ED')
            if float(a[32, 32]) > 0.5:
                hs.append(float(d[32, 32, 0]) - 2.0)
    hs = np.array(hs)
    stats = dict(run=run.name, camera_height_m=hcam, path_above_surface_m=dict(
        median=float(np.median(hs)), p10=float(np.percentile(hs, 10)), p90=float(np.percentile(hs, 90)), n=len(hs)))
    print(json.dumps(stats), flush=True)

    locs = [n // 4]
    for _ in range(2):
        dmin = np.min(np.linalg.norm(C[:, None, :] - C[locs][None], axis=2), axis=1)
        locs.append(int(np.argmax(dmin)))
    for li, i in enumerate(locs):
        up, f, right = ups[i], fwds[i], rights[i]
        T = C[i] + 10.0 * f - hcam * up
        cams = [('oblique', look(T - 30.0 * f + 25.0 * up, 30.0 * f - 25.0 * up, right)),
                ("bird's-eye 60 m", look(T + 60.0 * up, -up, right))]
        cols = []
        for cn, cc in cams:
            with torch.no_grad():
                img, al, _ = rend(sp, cc, K2t, w2, h2, sh, bg, aa, mode='RGB+ED')
            rgb = to8(img[..., :3])
            dep = img[..., 3].cpu().numpy()
            dep[al.cpu().numpy() < 0.5] = 1e9
            a_, n_all = draw_path(rgb, C, cc, K2)
            b_, n_vis = draw_path(rgb, C, cc, K2, dep)
            cols.append(np.concatenate([label(a_, f'old viewer: line always on top  {cn}'),
                                        label(b_, f'depth-tested ({n_vis}/{n_all} segments)  {cn}')], 0))
        cv2.imwrite(str(out / f'place_{li}_frame{i:05d}.jpg'), np.concatenate(cols, 1)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    json.dump(stats, open(out / 'stats.json', 'w'), indent=1)
    print('->', out, flush=True)


if __name__ == '__main__':
    main()
