#!/usr/bin/env python3
"""Diagnostic (GPU): which Gaussians paint the streaks seen from above / obliquely?

diag_needles.py showed that the "depth needles" (long along the mean training ray compared to the LARGEST visible
extent) are not the streaks: deleting them leaves the radial fans in the bird's-eye view. Here the streaks are
attributed directly: per novel view (oblique and bird's-eye at the diag_topdown places) the blending weight of every
Gaussian, compared to its training contribution and to its shape relative to the mean training viewing axis e:
  sd       extent along e (never seen in training)
  sp_max   largest extent perpendicular to e, sp_min smallest (what the training images show)
  card     sd / sp_min   (long along e compared to the thin visible side: needle OR edge-on card)
  needle   sd / sp_max   (diag_needles' ratio)
Histograms weighted by novel-view weight vs by training weight, and renders of the subsets alone.

  docker/run.sh python3 diag/diag_streak_attrib.py outputs/run/<run>
      -> outputs/cache/diag/streaks_<run>/{place_*.jpg, stats.json, stats.png}
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'diag'))
import gsplat_scene as G  # noqa: E402
from gsplat_route_crop import route_geometry, camera_height  # noqa: E402
from needle_geometry import view_scatter, view_axis, contribution  # noqa: E402
from diag_topdown import look, rend, subset, to8, label, dev  # noqa: E402


def axes_extents(sp, e, chunk=2_000_000):
    """sd along e, and the two principal extents of the projection onto the plane perpendicular to e."""
    N = len(e)
    sd, smax, smin = (torch.zeros(N, device=dev) for _ in range(3))
    for s in range(0, N, chunk):
        R = G.quat_to_rot(sp['quats'][s:s + chunk])
        s2 = torch.exp(2 * sp['scales'][s:s + chunk])
        ee = e[s:s + chunk]
        a = torch.where(ee[:, :1].abs() < 0.9, torch.tensor([1.0, 0, 0], device=dev), torch.tensor([0, 0, 1.0], device=dev))
        u = torch.nn.functional.normalize(torch.cross(ee, a, dim=1), dim=1)
        v = torch.cross(ee, u, dim=1)
        pe, pu, pv = (torch.einsum('nij,ni->nj', R, x) for x in (ee, u, v))
        q = lambda x, y: (s2 * x * y).sum(1)                                      # noqa: E731
        A, B, C_ = q(pu, pu), q(pu, pv), q(pv, pv)
        disc = (((A - C_) / 2) ** 2 + B ** 2).sqrt()
        sd[s:s + chunk] = q(pe, pe).clamp_min(0).sqrt()
        smax[s:s + chunk] = ((A + C_) / 2 + disc).clamp_min(0).sqrt()
        smin[s:s + chunk] = ((A + C_) / 2 - disc).clamp_min(1e-20).sqrt()
    return sd, smax, smin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--step', type=int, default=2)
    ap.add_argument('--region', type=int, nargs=6, action='append', default=[],
                    metavar=('PLACE', 'VIEW', 'X0', 'Y0', 'X1', 'Y1'),
                    help='also attribute a pixel box of a render tile (place index, view 0 oblique / 1 bird, '
                         'tile px at 0.4 scale); repeatable')
    a = ap.parse_args()
    t_all = time.time()
    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    out = ROOT / 'outputs' / 'cache' / 'diag' / f'streaks_{run.name}'
    out.mkdir(parents=True, exist_ok=True)
    ti = json.load(open(run / 'test_info.json'))
    ck = torch.load(run / 'ckpt.pt', map_location=dev, weights_only=False)
    track = ck['track']
    p = {**G.PARAMS, **G.TRACKS[track].get('params', {}), **ck['params']}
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
    test = np.arange(n) % p['test_every'] == 0
    train_ids = np.nonzero(~test)[0]
    N = len(sp['means'])
    hcam = camera_height(ti, run)

    ids = train_ids[::a.step]
    csum, S = view_scatter(sp, c2w, ids, K, W, H, aa)
    e, l1 = view_axis(csum, S)
    del S
    sd, smax, smin = axes_extents(sp, e)
    _, height = route_geometry(sp['means'], c2w, hcam)
    sc = torch.exp(sp['scales'])
    feats = {'card = sd/sp_min': sd / smin.clamp_min(1e-9), 'needle = sd/sp_max': sd / smax.clamp_min(1e-9),
             'visible aniso sp_max/sp_min': smax / smin.clamp_min(1e-9), 'largest scale [m]': sc.max(1).values,
             'height above road [m]': height, 'view concentration l1': l1}
    bins = {'card = sd/sp_min': [0, 1, 2, 3, 5, 10, 30, 100, 1e9], 'needle = sd/sp_max': [0, 0.5, 1, 2, 3, 5, 10, 1e9],
            'visible aniso sp_max/sp_min': [0, 2, 3, 5, 10, 30, 100, 1e9],
            'largest scale [m]': [0, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 1e9],
            'height above road [m]': [-1e9, 0, 0.5, 1, 2, 3, 5, 10, 20, 1e9], 'view concentration l1': [0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.01]}

    s2 = 0.4
    w2, h2 = int(W * s2) // 2 * 2, int(H * s2) // 2 * 2
    K2 = torch.tensor(K, dtype=torch.float32, device=dev)
    K2[:2] *= s2
    ups, fwds, rights = G.route_frames(c2w)
    locs = [n // 4]
    for _ in range(2):
        dmin = np.min(np.linalg.norm(C[:, None, :] - C[locs][None], axis=2), axis=1)
        locs.append(int(np.argmax(dmin)))
    novel = torch.zeros(N, device=dev)
    views = []
    for i in locs:
        up, f, right = ups[i], fwds[i], rights[i]
        T = C[i] + 10.0 * f - hcam * up
        views += [('oblique', i, look(T - 30.0 * f + 25.0 * up, 30.0 * f - 25.0 * up, right)),
                  ("bird's-eye 60 m", i, look(T + 60.0 * up, -up, right))]
    for _, _, cc in views:
        vm = torch.linalg.inv(torch.tensor(cc, dtype=torch.float32, device=dev))
        novel += contribution(sp, vm, K2, w2, h2, aa)
    # per-frame average training weight (half-res px) vs novel weight (0.4-res px): only relative use below
    tr = csum / len(ids)
    nv = novel / len(views)
    stats = dict(run=run.name, frames=len(ids), novel_views=len(views), hist={})
    with torch.no_grad():
        fig, ax = plt.subplots(2, 3, figsize=(20, 9))
        for k, (fn, x) in enumerate(feats.items()):
            b = np.array(bins[fn])
            xx = x.cpu().numpy()
            h_nv = np.array([nv.cpu().numpy()[(xx >= b[j]) & (xx < b[j + 1])].sum() for j in range(len(b) - 1)])
            h_tr = np.array([tr.cpu().numpy()[(xx >= b[j]) & (xx < b[j + 1])].sum() for j in range(len(b) - 1)])
            h_nv, h_tr = h_nv / h_nv.sum(), h_tr / h_tr.sum()
            lab = [f'{b[j]:g}-{b[j + 1]:g}' for j in range(len(b) - 1)]
            stats['hist'][fn] = dict(bins=lab, novel_weight=h_nv.tolist(), train_weight=h_tr.tolist())
            axx = ax.flat[k]
            xs = np.arange(len(lab))
            axx.bar(xs - 0.2, h_tr, 0.4, label='training views')
            axx.bar(xs + 0.2, h_nv, 0.4, label='oblique + bird\'s-eye views')
            axx.set_xticks(xs, lab, rotation=30)
            axx.set_title(fn)
            axx.grid(alpha=0.3)
            axx.legend()
        fig.suptitle(f'{run.name}: who paints the novel views (share of the blending weight)')
        fig.tight_layout()
        fig.savefig(out / 'stats.png', dpi=100)
        print(json.dumps(stats['hist'], indent=0), flush=True)

        card = feats['card = sd/sp_min']
        sets = [('all', torch.ones(N, dtype=torch.bool, device=dev)),
                ('card>5 & >0.5 m', (card > 5) & (height > 0.5)),
                ('card<=5 or <0.5 m (rest)', ~((card > 5) & (height > 0.5))),
                ('card>3 & >0.5 m', (card > 3) & (height > 0.5)),
                ('largest scale>0.3 m', sc.max(1).values > 0.3)]
        stats['sets'] = {nm: dict(count=int(m.sum()), novel_share=float(nv[m].sum() / nv.sum()),
                                  train_share=float(tr[m].sum() / tr.sum())) for nm, m in sets}
        print(json.dumps(stats['sets'], indent=1), flush=True)
        for li, i in enumerate(locs):
            cams = [v for v in views if v[1] == i]
            rows = []
            for nm, m in sets:
                ms = subset(sp, m)
                rows.append(np.concatenate([label(to8(rend(ms, cc, K2, w2, h2, sh, bg, aa)[0]), f'{nm}  {cn}')
                                            for cn, _, cc in cams], 1))
            cv2.imwrite(str(out / f'place_{li}_frame{i:05d}.jpg'), np.concatenate(rows, 0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        # pixel-box attribution: who paints the boxes, and how do they look alone / without them
        from gsplat import rasterization
        stats['regions'] = []
        for r_ in a.region:
            li, vi, x0, y0, x1, y1 = r_
            cn, _, cc = [v for v in views if v[1] == locs[li]][vi]
            msk = torch.zeros(h2, w2, device=dev)
            msk[y0:y1, x0:x1] = 1
            vm = torch.linalg.inv(torch.tensor(cc, dtype=torch.float32, device=dev))
            with torch.enable_grad():
                col = torch.zeros(N, 1, device=dev, requires_grad=True)
                o_, _, _ = rasterization(means=sp['means'], quats=sp['quats'], scales=sc,
                                         opacities=torch.sigmoid(sp['opacities']), colors=col, viewmats=vm[None],
                                         Ks=K2[None], width=w2, height=h2, packed=False,
                                         rasterize_mode='antialiased' if aa else 'classic')
                (o_[0, ..., 0] * msk).sum().backward()
            g = col.grad[:, 0]
            o = torch.argsort(g, descending=True)
            cg = torch.cumsum(g[o], 0) / g.sum()
            top = o[:int(torch.searchsorted(cg, torch.tensor(0.8, device=dev))) + 1]     # 80 % of the box's weight
            rec = dict(place=li, view=cn, box=[x0, y0, x1, y1], n_for_80pct=len(top), box_weight=float(g.sum()))
            for fn, x in feats.items():
                xx = x[top]
                ww = g[top]
                oo = torch.argsort(xx)
                cw = torch.cumsum(ww[oo], 0) / ww.sum()
                rec[fn] = {f'p{int(q * 100)}': float(xx[oo][min(len(xx) - 1, int(torch.searchsorted(cw, torch.tensor(q, device=dev))))])
                           for q in (0.1, 0.5, 0.9)}
            rec['train_contrib_per_frame_median'] = float(tr[top].median())
            rec['train_contrib_zero_frac'] = float((csum[top] == 0).float().mean())
            rec['opacity_median'] = float(torch.sigmoid(sp['opacities'][top]).median())
            # long axis vs up and vs e
            Rt = G.quat_to_rot(sp['quats'][top])
            la = torch.gather(Rt, 2, sc[top].argmax(1)[:, None, None].expand(-1, 3, 1))[..., 0]
            upv = torch.tensor(ups[locs[li]], dtype=torch.float32, device=dev)
            rec['long_axis_vs_up_abs_cos_median'] = float((la @ upv).abs().median())
            rec['long_axis_vs_e_abs_cos_median'] = float((la * e[top]).sum(1).abs().median())
            stats['regions'].append(rec)
            print(json.dumps(rec), flush=True)
            keep = torch.ones(N, dtype=torch.bool, device=dev)
            keep[top] = False
            ims = [label(to8(rend(sp, cc, K2, w2, h2, sh, bg, aa)[0]), f'all  {cn}'),
                   label(to8(rend(subset(sp, ~keep), cc, K2, w2, h2, sh, bg, aa)[0]), f'box painters alone  {cn}'),
                   label(to8(rend(subset(sp, keep), cc, K2, w2, h2, sh, bg, aa)[0]), f'without box painters  {cn}')]
            for im_ in ims:
                cv2.rectangle(im_, (x0, y0), (x1, y1), (255, 0, 0), 1)
            cv2.imwrite(str(out / f'region_{li}_{vi}_{x0}_{y0}.jpg'), np.concatenate(ims, 1)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    stats['seconds'] = time.time() - t_all
    json.dump(stats, open(out / 'stats.json', 'w'), indent=1)
    print('->', out, flush=True)


if __name__ == '__main__':
    main()
