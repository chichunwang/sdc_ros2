#!/usr/bin/env python3
"""Side-by-side novel views of several runs of the same track (GPU): oblique (30 m back, 25 m up), bird's-eye 60 m
and low oblique (20 m back, 6 m up) at the diag_topdown places. One image per place: a row per run.

  docker/run.sh python3 diag/compare_views.py <tag> outputs/run/<run>:<label> [outputs/run/<run>:<label> ...]
      -> outputs/cache/diag/compare_views_<tag>_place<k>.jpg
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


def main():
    tag = sys.argv[1]
    runs = [a.rsplit(':', 1) for a in sys.argv[2:]]
    out = ROOT / 'outputs' / 'cache' / 'diag'
    rows = None
    for r, name in runs:
        run = Path(r) if Path(r).is_absolute() else ROOT / r
        ti = json.load(open(run / 'test_info.json'))
        ck = torch.load(run / 'ckpt.pt', map_location=dev, weights_only=False)
        p = {**G.PARAMS, **G.TRACKS[ck['track']].get('params', {}), **ck['params']}
        sp = {k: v.detach() for k, v in ck['splats'].items()}
        sh, bg, aa = p['sh_degree'], ck['bg'], p.get('antialiased', False)
        if rows is None:                                   # cameras from the first run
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
            K2 = torch.tensor(K, dtype=torch.float32, device=dev)
            K2[:2] *= s2
            ups, fwds, rights = G.route_frames(c2w)
            locs = [n // 4]
            for _ in range(2):
                dmin = np.min(np.linalg.norm(C[:, None, :] - C[locs][None], axis=2), axis=1)
                locs.append(int(np.argmax(dmin)))
            place_cams = []
            for i in locs:
                up, f, right = ups[i], fwds[i], rights[i]
                T = C[i] + 10.0 * f - hcam * up
                place_cams.append([('oblique', look(T - 30.0 * f + 25.0 * up, 30.0 * f - 25.0 * up, right)),
                                   ("bird's-eye 60 m", look(T + 60.0 * up, -up, right)),
                                   ('low oblique', look(T - 20.0 * f + 6.0 * up, 20.0 * f - 6.0 * up, right))])
            rows = [[] for _ in locs]
        with torch.no_grad():
            for li, cams in enumerate(place_cams):
                rows[li].append(np.concatenate([label(to8(rend(sp, cc, K2, w2, h2, sh, bg, aa)[0]), f'{name}  {cn}')
                                                for cn, cc in cams], 1))
        del ck, sp
        torch.cuda.empty_cache()
    for li, i in enumerate(locs):
        f_ = out / f'compare_views_{tag}_place{li}_frame{i:05d}.jpg'
        cv2.imwrite(str(f_), np.concatenate(rows[li], 0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        print('->', f_, flush=True)


if __name__ == '__main__':
    main()
