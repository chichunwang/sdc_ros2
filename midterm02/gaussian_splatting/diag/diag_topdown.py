#!/usr/bin/env python3
"""Diagnostic (GPU): why does the reconstruction look bad from above, and would a fused coloured point cloud do better?

All training cameras sit at car height and look forward, so every Gaussian was only ever seen from a low elevation,
and whatever is hidden behind something in every training view gets no gradient at all. This script measures both and
renders the same places from 5 -> 90 deg elevation:

  1. visibility pass over the training frames (every `--step`-th): contribution of each Gaussian to the rendered alpha
     of the frame = d(sum of alpha)/d(opacity) (exact, occlusion-aware: zero when it is fully hidden or outside).
     Per Gaussian: summed contribution, max camera elevation over the frames it contributes to, number of frames,
     contribution-weighted viewing direction.
  2. per-Gaussian stats (opacity weighted): max training elevation, footprint seen from above / footprint seen in
     training, orientation of the flat Gaussians on the road surface (lying flat or standing up facing the cameras),
     long axis vs viewing ray (depth needles), colour change of the spherical harmonics training direction -> down.
  3. a fused coloured point cloud from the same LoGeR depths / poses / masks as the 3DGS init (every `--pc-step`-th
     frame, voxel `--voxel` m, voxel colour = mean over frames, keep voxels seen in >= `--min-frames` frames),
     rendered as small opaque isotropic splats -- the "colour the points, overlay them, then clean the cloud" idea.
  4. post-hoc pruning of the 3DGS model: (a) drop Gaussians that never contribute to a training frame, (b) also drop
     those farther than `--cloud-dist` m from the fused cloud.
  5. renders: orbit around a road point 10 m ahead at 5/30/60/90 deg, a 40 m bird's-eye view, and driver-view masked
     PSNR (no sky / hood) of every variant on 40 held-out frames.

  docker/run.sh python3 diag/diag_topdown.py outputs/run/<run> [--step 2] [--pc-step 2] [--voxel 0.05]
      -> outputs/cache/diag/topdown_<run>/{orbit_*.jpg, birdseye_*.jpg, stats.png, stats.json}
"""
import argparse
import json
import math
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
import gsplat_scene as G  # noqa: E402

C0 = 0.28209479177387814
dev = torch.device('cuda')


def look(C, z, right):
    """c2w from camera centre C, forward z and a right vector (camera axes x right, y down, z forward)."""
    z = z / np.linalg.norm(z)
    x = right - z * (right @ z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, :3] = np.stack([x, y, z], 1)
    m[:3, 3] = C
    return m


def rend(splats, c2w, K, w, h, sh, bg, aa, mode='RGB'):
    vm = torch.linalg.inv(torch.tensor(c2w, dtype=torch.float32, device=dev))
    img, alpha, info = G.render(splats, vm, K, w, h, sh, bg, mode=mode, aa=aa)
    return img, alpha[..., 0], info


def contribution(sp, c2w, K, w, h, aa):
    """Blending weight of Gaussian i summed over the frame's pixels, sum_px T_i alpha_i = d(sum of the rendered
    colour)/d(colour_i): zero when it is hidden (T ~ 0) or outside; unit = pixels of this render."""
    from gsplat import rasterization
    col = torch.zeros(len(sp['means']), 1, device=dev, requires_grad=True)
    vm = torch.linalg.inv(torch.tensor(c2w, dtype=torch.float32, device=dev))
    out, _, _ = rasterization(
        means=sp['means'], quats=sp['quats'], scales=torch.exp(sp['scales']),
        opacities=torch.sigmoid(sp['opacities']), colors=col, viewmats=vm[None], Ks=K[None], width=w,
        height=h, packed=False, rasterize_mode='antialiased' if aa else 'classic')
    out.sum().backward()
    return col.grad[:, 0]


def subset(sp, keep):
    return {k: v[keep] for k, v in sp.items()}


def to8(img):
    return (img[..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def label(im, txt):
    im = im.copy()
    cv2.putText(im, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(im, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
    return im


def quat_to_mat(q):
    w, x, y, z = q.unbind(1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--step', type=int, default=2, help='visibility pass: every step-th training frame')
    ap.add_argument('--pc-step', type=int, default=2, help='fused cloud: every pc-step-th frame')
    ap.add_argument('--voxel', type=float, default=0.05)
    ap.add_argument('--min-frames', type=int, default=3)
    ap.add_argument('--contrib', type=float, default=0.02, help='seen in a frame: blending weight > this [half-res px]')
    ap.add_argument('--cloud-dist', type=float, default=0.3)
    ap.add_argument('--cloud-frames', choices=['all', 'test'], default='all',
                    help="test: build the fused cloud from the held-out frames only -- an independent top-down "
                         "reference for models trained with the GS8 top-down loss (whose target is the cloud of the "
                         "training frames)")
    a = ap.parse_args()
    t_all = time.time()
    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    out = ROOT / 'outputs' / 'cache' / 'diag' / (f'topdown_{run.name}' + ('_testcloud' if a.cloud_frames == 'test' else ''))
    out.mkdir(parents=True, exist_ok=True)
    ti = json.load(open(run / 'test_info.json'))
    ck = torch.load(run / 'ckpt.pt', map_location=dev, weights_only=False)
    track = ck['track']
    p = {**G.PARAMS, **G.TRACKS[track].get('params', {}), **ck['params']}
    sp = {k: v.detach() for k, v in ck['splats'].items()}
    sh, bg, aa = p['sh_degree'], ck['bg'], p.get('antialiased', False)
    cfg = G.TRACKS[track]
    data = G.M2 / cfg['data']

    # poses / intrinsics exactly as in training
    ts, c2w = G.read_result(G.resolve(cfg['poses']))
    c2w = c2w.copy()
    c2w[:, :3, 3] *= ti['parameters']['pose_scale_to_metres']
    assert not ti['parameters']['params'].get('frames'), 'run on a full-track or merged run'
    n = len(ts)
    cal, _ = G.find_calibration(json.load(open(G.resolve(cfg['calib']))))
    K = np.array([[cal['fx'], 0, cal['cx']], [0, cal['fy'], cal['cy']], [0, 0, 1]], np.float64)
    cam = json.load(open(data / 'camera_info.json'))
    cam.update(k1=cal['k1'], k2=cal['k2'])
    W, H = int(cam['width']), int(cam['height'])
    C = c2w[:, :3, 3]
    test = np.arange(n) % p['test_every'] == 0
    train_ids = np.nonzero(~test)[0]
    N = len(sp['means'])
    print(f'{run.name}: track {track}, {N:,} Gaussians, {n} frames', flush=True)

    def local_up(i):
        lo, hi = max(0, i - 50), min(n, i + 51)
        u = -c2w[lo:hi, :3, 1].mean(0)
        return u / np.linalg.norm(u)

    # ------------------------------------------------------------------ 1. visibility pass (contribution)
    t0 = time.time()
    s4 = 0.25
    w4, h4 = int(W * s4), int(H * s4)
    K4 = torch.tensor(K, dtype=torch.float32, device=dev)
    K4[:2] *= s4
    max_elev = torch.full((N,), -91.0, device=dev)
    n_obs = torch.zeros(N, dtype=torch.int32, device=dev)
    csum = torch.zeros(N, device=dev)
    dir_sum = torch.zeros(N, 3, device=dev)
    wv, hv = W // 2, H // 2
    Kv = torch.tensor(K, dtype=torch.float32, device=dev)
    Kv[:2] *= 0.5
    vis_frames = train_ids[::a.step]
    for i in vis_frames:
        up = torch.tensor(local_up(i), dtype=torch.float32, device=dev)
        g = contribution(sp, c2w[i], Kv, wv, hv, aa)
        with torch.no_grad():
            idx = torch.nonzero(g > a.contrib)[:, 0]
            d = torch.tensor(C[i], dtype=torch.float32, device=dev) - sp['means'][idx]
            d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-6)
            e = torch.rad2deg(torch.asin((d @ up).clamp(-1, 1)))
            max_elev[idx] = torch.maximum(max_elev[idx], e)
            n_obs[idx] += 1
            csum += g
            dir_sum[idx] += d * g[idx, None]
    t_vis = time.time() - t0
    up_g = np.mean([local_up(i) for i in vis_frames], 0)
    up_g /= np.linalg.norm(up_g)
    print(f'visibility: {len(vis_frames)} frames in {t_vis:.0f} s', flush=True)

    hs = []                       # camera height above the road: rendered depth at the bottom-centre of training views
    with torch.no_grad():
        Kinv = np.linalg.inv(K4.cpu().numpy().astype(np.float64))
        for i in train_ids[:: max(1, len(train_ids) // 40)]:
            up = local_up(i)
            img, _, _ = rend(sp, c2w[i], K4, w4, h4, sh, bg, aa, mode='ED')
            r = int(h4 * 0.70)
            for c in range(int(w4 * 0.4), int(w4 * 0.6), 4):
                Pw = c2w[i, :3, :3] @ (Kinv @ np.array([c + 0.5, r + 0.5, 1.0]) * float(img[r, c, 0])) + C[i]
                hs.append(float((C[i] - Pw) @ up))
    hcam = float(np.median(hs))
    print(f'camera height above the road ~ {hcam:.2f} m', flush=True)

    # ------------------------------------------------------------------ 2. per-Gaussian stats
    from gsplat import spherical_harmonics
    with torch.no_grad():
        opa = torch.sigmoid(sp['opacities'])
        seen = n_obs > 0
        wgt = opa * seen
        sc = torch.exp(sp['scales'])
        ss, order = sc.sort(dim=1, descending=True)
        R = quat_to_mat(torch.nn.functional.normalize(sp['quats'], dim=1))
        long_axis = torch.gather(R, 2, order[:, None, :1].expand(-1, 3, 1))[..., 0]
        mdir = torch.nn.functional.normalize(dir_sum, dim=1)
        align = (long_axis * mdir).sum(1).abs()
        aniso = ss[:, 0] / ss[:, 1].clamp_min(1e-6)
        needle = (aniso > 3) & (align > 0.9)
        coeffs = torch.cat([sp['sh0'], sp['shN']], 1)
        dn = torch.tensor(-up_g, dtype=torch.float32, device=dev)                   # camera above, looking down
        dcol = torch.empty(N, device=dev)
        B = 2_000_000
        for s0 in range(0, N, B):
            cf = coeffs[s0:s0 + B]
            ct = torch.clamp_min(spherical_harmonics(sh, -mdir[s0:s0 + B], cf) + 0.5, 0).clamp(max=1)
            cd = torch.clamp_min(spherical_harmonics(sh, dn.expand(len(cf), 3), cf) + 0.5, 0).clamp(max=1)
            dcol[s0:s0 + B] = (ct - cd).abs().mean(1)
        me = max_elev.clamp(min=-90)
        # footprint of a 3-D Gaussian seen along d ~ s1 s2 s3 sqrt(sum_k (d.a_k)^2 / s_k^2) (marginal over the image
        # plane); ratio top view / training direction < 1: it is seen more edge-on from above than in training
        upt = torch.tensor(up_g, dtype=torch.float32, device=dev)
        fp_up = ((torch.einsum('nik,i->nk', R, upt) / sc) ** 2).sum(1).sqrt()
        fp_tr = ((torch.einsum('nik,ni->nk', R, mdir) / sc) ** 2).sum(1).sqrt()
        fp_ratio = fp_up / fp_tr.clamp_min(1e-9)
        normal = torch.gather(R, 2, order[:, None, 2:3].expand(-1, 3, 1))[..., 0]   # axis of the smallest scale
        ncos = (normal @ upt).abs()
        flat = ss[:, 2] / ss[:, 1].clamp_min(1e-9) < 0.5
        from scipy.spatial import cKDTree as _T
        _, nc = _T(C).query(sp['means'].cpu().numpy(), workers=-1)
        rel = sp['means'] - torch.tensor(C[nc] - hcam * up_g, dtype=torch.float32, device=dev)
        hgt = rel @ upt
        hor = (rel - hgt[:, None] * upt).norm(dim=1)
        ground = seen & (hgt.abs() < 0.3) & (hor < 8.0)

        def wq(x, qs):
            x, ww = x[seen].float().cpu().numpy(), wgt[seen].cpu().numpy()
            o = np.argsort(x)
            cw = np.cumsum(ww[o]) / ww.sum()
            return [float(x[o][min(len(x) - 1, np.searchsorted(cw, qq))]) for qq in qs]

        def wfrac(mask):
            return float((wgt * mask).sum() / wgt.sum())

        stats = dict(
            run=run.name, track=track, n_gaussians=N, camera_height_m=hcam, visibility_frames=len(vis_frames), contrib_threshold=a.contrib,
            unseen_count_frac=float((~seen).float().mean()),
            unseen_frac_by_opacity=float((opa * ~seen).sum() / opa.sum()),
            max_elev_deg_quantiles_w=dict(zip(['p10', 'p50', 'p90', 'p99'], wq(me, [0.1, 0.5, 0.9, 0.99]))),
            frac_max_elev_gt30=wfrac(me > 30), frac_max_elev_gt60=wfrac(me > 60),
            n_obs_median_w=wq(n_obs, [0.5])[0],
            needle_frac=wfrac(needle), long_axis_ray_align_median_w=wq(align, [0.5])[0],
            aniso_median_w=wq(aniso, [0.5])[0],
            sh_colour_change_topdown_median_w=wq(dcol, [0.5])[0], sh_colour_change_gt015_frac=wfrac(dcol > 0.15),
            footprint_top_over_train_median_w=wq(fp_ratio, [0.5])[0], footprint_top_lt05_frac=wfrac(fp_ratio < 0.5),
            ground=dict(definition='seen, |height above road| < 0.3 m, < 8 m from the route',
                        opacity_share=float((wgt * ground).sum() / wgt.sum()),
                        flat_frac=float((wgt * ground * flat).sum() / (wgt * ground).sum()),
                        flat_normal_up_cos_median=float(np.median(ncos[ground & flat].cpu().numpy())) if (ground & flat).any() else None,
                        flat_lying_frac=float((wgt * ground * flat * (ncos > 0.9)).sum() / (wgt * ground * flat).sum()),
                        footprint_top_over_train_median=float(np.median(fp_ratio[ground].cpu().numpy())),
                        opacity_median=float(opa[ground].median()), opacity_p90=float(opa[ground].quantile(0.9))),
        )
    print(json.dumps(stats, indent=1), flush=True)

    # ------------------------------------------------------------------ 3. fused coloured point cloud
    t0 = time.time()
    dist = np.array([cal['k1'], cal['k2'], 0, 0, 0.0])
    maps = cv2.initUndistortRectifyMap(K, dist, None, K, (W, H), cv2.CV_32FC1)
    valid = cv2.remap(np.full((H, W), 255, np.uint8), maps[0], maps[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) == 255
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hood, _ = G.hood_mask(G.load_images([data / 'images' / f'{ts[i]}.jpg' for i in np.linspace(0, n - 1, 200).astype(int)], maps), valid, p)
    mask = valid & ~hood
    sky_cache = sorted((ROOT / 'outputs' / 'cache' / 'sky').glob(f'track{track}_*.npz'))[0]
    z = np.load(sky_cache)
    assert int(z['n']) == n and (H * W) % 8 == 0
    fb = H * W // 8
    bits = z['bits']
    pc_frames = np.arange(0, n, a.pc_step) if a.cloud_frames == 'all' else np.nonzero(test)[0]
    plys = [data / 'raw_ply' / f'{t}.ply' for t in ts]
    pc_xyz, pc_rgb, fcount, n_vox = G.fused_cloud(
        plys, pc_frames, c2w, K, cam, mask, p, lambda i: np.unpackbits(bits[i * fb:(i + 1) * fb]).reshape(H, W).astype(bool),
        a.voxel, a.min_frames)
    t_pc = time.time() - t0
    print(f'fused cloud: {fcount:,} points from {len(pc_frames)} frames -> {n_vox:,} voxels -> {len(pc_xyz):,} seen '
          f'in >= {a.min_frames} frames ({t_pc:.0f} s)', flush=True)
    M = len(pc_xyz)
    pc = dict(means=torch.tensor(pc_xyz, device=dev), quats=torch.tensor([[1., 0, 0, 0]], device=dev).repeat(M, 1),
              scales=torch.full((M, 3), math.log(a.voxel * 0.6), device=dev),
              opacities=torch.full((M,), 4.0, device=dev),
              sh0=((torch.tensor(pc_rgb, device=dev) - 0.5) / C0)[:, None], shN=torch.zeros(M, 0, 3, device=dev))
    stats.update(fused_cloud=dict(source=a.cloud_frames, frames=len(pc_frames), raw_points=fcount, voxels=int(n_vox), kept=int(len(pc_xyz)),
                                  voxel_m=a.voxel, min_frames=a.min_frames, seconds=t_pc))

    # ------------------------------------------------------------------ 4. pruned 3DGS variants
    from scipy.spatial import cKDTree
    t0 = time.time()
    dcl, _ = cKDTree(pc_xyz).query(sp['means'].cpu().numpy(), workers=-1, distance_upper_bound=5.0)
    near = torch.from_numpy(dcl < a.cloud_dist).to(dev)
    keep_seen = seen
    keep_both = seen & near
    stats['prune'] = dict(seen_kept=int(keep_seen.sum()), seen_and_near_cloud_kept=int(keep_both.sum()),
                          near_cloud_frac_of_seen_by_opacity=float((wgt * near).sum() / wgt.sum()),
                          cloud_dist_m=a.cloud_dist, seconds=time.time() - t0)
    print('prune:', stats['prune'], flush=True)
    sp_seen = subset(sp, keep_seen)
    sp_both = subset(sp, keep_both)
    cmap = plt.get_cmap('turbo')
    ecol = torch.tensor(cmap(np.clip(me.cpu().numpy() / 60.0, 0, 1))[:, :3], dtype=torch.float32, device=dev)
    ecol[~seen] = torch.tensor([1.0, 0.0, 1.0], device=dev)
    sp_elev = dict(sp, sh0=((ecol - 0.5) / C0)[:, None], shN=sp['shN'][:, :0])
    sp_sh0 = dict(sp, shN=sp['shN'][:, :0])
    variants = [('3DGS', sp, sh), ('3DGS: never-seen removed', sp_seen, sh),
                (f'3DGS: + >{a.cloud_dist:g} m from cloud removed', sp_both, sh), ('fused cloud', pc, 0)]

    # ------------------------------------------------------------------ 5. renders
    s2 = 0.4
    w2, h2 = int(W * s2) // 2 * 2, int(H * s2) // 2 * 2
    K2 = torch.tensor(K, dtype=torch.float32, device=dev)
    K2[:2] *= s2

    # 3 places spread out in space (farthest-point sampling of the camera centres; Track1 drives one loop 3 times,
    # so evenly spaced frame indices can land on the same corner)
    locs = [n // 4]
    for _ in range(2):
        dmin = np.min(np.linalg.norm(C[:, None, :] - C[locs][None], axis=2), axis=1)
        locs.append(int(np.argmax(dmin)))
    elevs = [5, 30, 60, 90]
    cover = {v[0]: [] for v in variants}
    agree = {v[0]: [] for v in variants if v[0] != 'fused cloud'}
    alpha_on = {v[0]: [] for v in variants if v[0] != 'fused cloud'}   # 3DGS alpha from above where the cloud is dense
    for li, i in enumerate(locs):
        up = local_up(i)
        f = c2w[i, :3, 2] - up * (c2w[i, :3, 2] @ up)
        f /= np.linalg.norm(f)
        right = np.cross(-up, f)
        T = C[i] + 10.0 * f - hcam * up
        rows = []
        with torch.no_grad():
            for name, model, shd in variants:
                row = []
                for e in elevs:
                    er = math.radians(e)
                    Cc = T - 12.0 * math.cos(er) * f + 12.0 * math.sin(er) * up
                    img, _, _ = rend(model, look(Cc, T - Cc, right), K2, w2, h2, shd, bg, aa)
                    row.append(label(to8(img), f'{name}  {e} deg'))
                rows.append(np.concatenate(row, 1))
            mb = look(T + 40.0 * up, -up, right)                    # bird's eye, 40 m above the road point
            ims = []
            cimg, calpha, _ = rend(pc, mb, K2, w2, h2, 0, bg, aa)
            cm_ = calpha > 0.95                  # where the cloud is dense: compare colours there
            for name in agree:
                model, shd = {v[0]: (v[1], v[2]) for v in variants}[name]
                img, al_, _ = rend(model, mb, K2, w2, h2, shd, bg, aa)
                alpha_on[name].append(float(al_[cm_].mean()))
                mse = ((img[..., :3].clamp(0, 1) - cimg[..., :3].clamp(0, 1)) ** 2)[cm_].mean()
                agree[name].append(float(-10 * torch.log10(mse)))
            for name, model, shd in [('3DGS', sp, sh), ('3DGS SH degree 0', sp_sh0, 0),
                                     ('3DGS: max training elevation (magenta = never seen)', sp_elev, 0)] + variants[1:]:
                img, alpha, _ = rend(model, mb, K2, w2, h2, shd, bg, aa)
                ims.append(label(to8(img), name))
                if name in cover:
                    cover[name].append(float((alpha > 0.5).float().mean()))
        cv2.imwrite(str(out / f'orbit_{li}_frame{i:05d}.jpg'), np.concatenate(rows, 0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(str(out / f'birdseye_{li}_frame{i:05d}.jpg'),
                    np.concatenate([np.concatenate(ims[:3], 1), np.concatenate(ims[3:], 1)], 0)[..., ::-1],
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    stats['birdseye_alpha_gt05'] = {k: float(np.mean(v)) for k, v in cover.items()}
    stats['birdseye_psnr_vs_cloud'] = {k: float(np.mean(v)) for k, v in agree.items()}   # proxy, cloud != truth
    stats['birdseye_alpha_where_cloud_dense'] = {k: float(np.mean(v)) for k, v in alpha_on.items()}

    # driver view, held-out frames: masked PSNR (no hood, no sky); 3DGS variants with the neighbours' exposure
    t0 = time.time()
    psnr = {v[0]: [] for v in variants}
    tids = np.nonzero(test)[0]
    tids = tids[np.linspace(0, len(tids) - 1, 40).astype(int)]
    Kf = torch.tensor(K, dtype=torch.float32, device=dev)
    with torch.no_grad():
        for i in tids:
            gt = torch.from_numpy(G.load_images([data / 'images' / f'{ts[i]}.jpg'], maps)[0]).to(dev).float() / 255
            sky = np.unpackbits(bits[i * fb:(i + 1) * fb]).reshape(H, W).astype(bool)
            mk = torch.from_numpy(mask & ~sky).to(dev)
            nb = [j for j in (i - 1, i + 1) if 0 <= j < n and not test[j]]
            e = ck['expo'][nb].mean(0)
            for name, model, shd in variants:
                img, _, _ = rend(model, c2w[i], Kf, W, H, shd, bg, aa)
                if name != 'fused cloud':
                    img = G.apply_expo(img[..., :3], e)
                mse = ((img[..., :3].clamp(0, 1) - gt) ** 2)[mk].mean()
                psnr[name].append(float(-10 * torch.log10(mse)))
    stats['driver_view_masked_psnr'] = {k: float(np.mean(v)) for k, v in psnr.items()}
    stats['timings_seconds'] = dict(visibility=t_vis, fused_cloud=t_pc, psnr=time.time() - t0, total=time.time() - t_all)

    # ------------------------------------------------------------------ 6. stats figure
    me_np, w_np = me[seen].cpu().numpy(), wgt[seen].cpu().numpy()
    fig, ax = plt.subplots(2, 4, figsize=(22, 9.5))
    ax[0, 0].hist(me_np, bins=np.arange(-40, 92, 2), weights=w_np / w_np.sum(), color='tab:blue')
    for e, c in ((90, 'tab:red'), (60, 'tab:orange'), (30, 'tab:green')):
        ax[0, 0].axvline(e, color=c, ls='--', label=f'view from {e} deg')
    ax[0, 0].set_xlabel('highest camera elevation the Gaussian was seen from in training [deg]')
    ax[0, 0].set_ylabel('opacity-weighted fraction (seen Gaussians)')
    q = stats['max_elev_deg_quantiles_w']
    ax[0, 0].set_title(f'max training elevation: p50 {q["p50"]:.1f}, p99 {q["p99"]:.1f} deg')
    ax[0, 0].legend()
    nb_ = n_obs[seen].cpu().numpy()
    ax[0, 1].hist(np.log10(nb_.clip(1)), bins=40, weights=w_np / w_np.sum(), color='tab:purple')
    ax[0, 1].set_xlabel(f'log10 frames the Gaussian contributes to (every {a.step}-th training frame)')
    ax[0, 1].set_title(f'never seen: {stats["unseen_count_frac"]:.1%} of Gaussians, {stats["unseen_frac_by_opacity"]:.1%} of opacity')
    al, an = align[seen].cpu().numpy(), aniso[seen].cpu().numpy()
    ax[1, 0].hist2d(al, np.log10(an.clip(1, 100)), bins=[40, 40], weights=w_np, cmap='magma', cmin=1e-9)
    ax[1, 0].set_xlabel('|cos| long axis vs training viewing ray')
    ax[1, 0].set_ylabel('log10 (largest / middle scale)')
    ax[1, 0].set_title(f'depth needles (aniso>3, |cos|>0.9): {stats["needle_frac"]:.1%} of opacity')
    dc = dcol[seen].cpu().numpy()
    ax[1, 1].hist(dc, bins=np.linspace(0, 0.6, 61), weights=w_np / w_np.sum(), color='tab:brown')
    ax[1, 1].set_xlabel('mean |RGB| change of SH colour: training direction -> straight down')
    ax[1, 1].set_title(f'median {stats["sh_colour_change_topdown_median_w"]:.3f}; > 0.15: {stats["sh_colour_change_gt015_frac"]:.1%}')
    gw = (wgt * ground * flat)[ground & flat].cpu().numpy()
    ax[0, 2].hist(ncos[ground & flat].cpu().numpy(), bins=np.linspace(0, 1, 41), weights=gw / gw.sum(), color='tab:green')
    ax[0, 2].set_xlabel('|cos| (thinnest axis, up)   1 = lying flat on the road, 0 = standing up')
    ax[0, 2].set_ylabel('opacity-weighted fraction')
    gd = stats['ground']
    ax[0, 2].set_title(f'flat Gaussians on the road surface: {gd["flat_lying_frac"]:.0%} lie flat (|cos|>0.9)')
    fr, fw = fp_ratio[seen].cpu().numpy(), w_np
    gr = fp_ratio[ground].cpu().numpy()
    bins = np.logspace(-3, 1, 61)
    ax[0, 3].hist(fr, bins=bins, weights=fw / fw.sum(), histtype='step', lw=2, color='tab:blue', label='all seen')
    ax[0, 3].hist(gr, bins=bins, weights=np.ones_like(gr) / len(gr), histtype='step', lw=2, color='tab:green', label='road surface')
    ax[0, 3].axvline(1, color='k', ls=':')
    ax[0, 3].set_xscale('log')
    ax[0, 3].set_xlabel('footprint seen from above / footprint seen in training')
    ax[0, 3].set_title(f'median {stats["footprint_top_over_train_median_w"]:.2f} (road {gd["footprint_top_over_train_median"]:.2f}): edge-on from above')
    ax[0, 3].legend()
    names = [v[0] for v in variants]
    short = ['3DGS', 'never-seen\nremoved', f'+ far from\ncloud removed', 'fused\ncloud']
    cl = ['tab:blue', 'tab:cyan', 'tab:olive', 'tab:gray']
    vals = [stats['driver_view_masked_psnr'][k] for k in names]
    ax[1, 2].bar(short, vals, color=cl)
    for x, v in enumerate(vals):
        ax[1, 2].text(x, v + 0.2, f'{v:.2f}', ha='center')
    ax[1, 2].set_ylabel('PSNR [dB], 40 held-out driver views, no sky / hood')
    ax[1, 2].set_title('driver view (what training optimises)')
    vals = [stats['birdseye_alpha_gt05'][k] for k in names]
    ax[1, 3].bar(short, vals, color=cl)
    for x, v in enumerate(vals):
        ax[1, 3].text(x, v + 0.01, f'{v:.2f}', ha='center')
    ax[1, 3].set_ylabel('fraction of pixels with alpha > 0.5')
    ax[1, 3].set_title("bird's-eye (40 m up) coverage, 3 places")
    for x_ in ax.flat:
        x_.grid(alpha=0.3)
    fig.suptitle(f'{run.name}: why the top-down view degrades (training cameras ~{hcam:.1f} m above the road, looking forward)')
    fig.tight_layout()
    fig.savefig(out / 'stats.png', dpi=110)
    json.dump(stats, open(out / 'stats.json', 'w'), indent=1)
    print(json.dumps(stats, indent=1), flush=True)
    print('->', out, flush=True)


if __name__ == '__main__':
    main()
