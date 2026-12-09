#!/usr/bin/env python3
"""Gaussian splatting scene reconstruction from our best poses (gsplat v1.5.3 rasteriser, own training loop).

Pipeline (per track, parameters in TRACKS / PARAMS below):
  1. poses: official result CSV (camera-to-world, OpenCV axes) of the best run, rescaled to ~metres with one global
     factor from a Sim(3) fit to a gslam run of the same track (gslam registers LoGeR clouds, so it is ~metric);
  2. images: undistorted with the same self-calibrated K + k1/k2 that produced the poses (DROID / BA ran on these);
     mask = valid after undistortion AND not the ego hood (bottom pixels that hardly change over the sequence);
  3. init: LoGeR raw_ply points (camera frame, ~metres) of every `init_step`-th frame, depth-gated, moved to world
     with the poses, voxel-downsampled;
  4. train: 3DGS-MCMC (gsplat MCMCStrategy, capped number of Gaussians), L1 + D-SSIM on masked pixels, per-image
     exposure (RGB gain + bias) and a learnable background colour for the overcast sky; every `test_every`-th
     frame is held out and never trained on;
  5. eval on held-out frames: PSNR / SSIM / LPIPS(alex) on masked pixels; a held-out frame's exposure is the mean of
     its two training neighbours (also reported with identity exposure);
  6. outputs go into a new run gaussian_splatting/outputs/run/track0X_{full,test}_YYMMDDHHmm/ (full = default number
     of steps, test = --iters override): splats.ply (standard 3DGS layout, opens in any 3DGS viewer), ckpt.pt,
     metrics_test.csv, train_log.csv, test_info.json, renders/, videos/, analysis/.

The poses are NOT refined here: the scene quality is a direct check of the SLAM poses.
Inputs: inputs/trackXX/ (copied by scripts/copy_inputs.py, SHA-checked here); images / LoGeR clouds from midterm02/data/.

  (in midterm02/gaussian_splatting/)
  docker/run.sh python3 scripts/gsplat_scene.py --track 01
  docker/run.sh python3 scripts/gsplat_scene.py --track 01 --iters 2000          # quick smoke test
  docker/run.sh python3 scripts/gsplat_scene.py --render-only outputs/run/<run>  # re-render videos from ckpt.pt
"""
import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

GS_ROOT = Path(__file__).resolve().parents[1]     # midterm02/gaussian_splatting (this project)
M2 = GS_ROOT.parent                               # midterm02 (data/ is read from here, never written)
sys.path.insert(0, str(GS_ROOT / 'scripts'))
from create_run import create_run, digest  # noqa: E402

TRACKS = {
    # sources of inputs/trackXX/ are listed in scripts/copy_inputs.py and inputs/trackXX/manifest.json
    '01': dict(data='data/data_VSLAM-T1/Track1/data',                           # under midterm02/
               poses='inputs/track01/poses.csv',                                # D2, Private 0.063 (selected, 1st)
               calib='inputs/track01/pose_run_test_info.json',                  # parameters.calibration
               metric_ref='inputs/track01/metric_ref.csv',                      # gslam E21 (LoGeR-registered)
               params=dict(cap_max=5_000_000)),                                # ~195 m route
    '02': dict(data='data/data_VSLAM-T2/Track2/data',
               poses='inputs/track02/poses.csv',                                # guided, Private 0.419 (best Track2)
               calib='inputs/track02/pose_run_test_info.json',                  # summary.bundle.calibration
               metric_ref='inputs/track02/metric_ref.csv',                      # gslam E27 (BA input)
               params=dict(cap_max=15_000_000, iters=90000, refine_stop=75000,     # ~2.1 km route, 3x the frames
                           init_voxel=0.15),                                   # 0.10 m gives 13.5 M (too close to the cap)
               # --segment K: 656 frames (~190 m, like the validated SEG test), starts every 512 frames (a multiple of 8,
               # so the local 1-in-8 held-out split is the global one), 144 frames overlap; gsplat_merge.py joins them
               segments=[(512 * k, min(512 * k + 656, 4206)) for k in range(8)],
               # --block K (2026-11-27): Track2 drives every street twice, in opposite directions (4111 of 4206 frames
               # have a camera > 300 frames away within 8 m, heading cos -0.99), so time segments rebuild each street
               # twice, from one direction each. Blocks are spatial instead (as in VastGaussian): k-means of the
               # camera centres in the ground plane = block cores; a block trains on its core frames plus every frame
               # within `margin` metres of a core camera (both passes, like Track1's laps).
               blocks=dict(k=5, margin=30.0, seed=0)),        # k=5: 770-1701 frames, <= 83 m wide (diag/diag_blocks.py)
}
PARAMS = dict(
    seed=0,
    test_every=8,             # every 8th frame held out (standard 3DGS protocol)
    iters=30000,
    sh_degree=3, sh_every=1000,
    init_step=8, init_voxel=0.10, min_depth=1.0, max_depth=60.0,
    cap_max=3_000_000,        # MCMC: maximum number of Gaussians
    init_opacity=0.5, init_scale=0.1,   # 3DGS-MCMC recipe: start small and opaque (x kNN distance)
    refine_start=500, refine_stop=25000, refine_every=100,
    scene_scale=20.0,         # metres: typical working depth, sets the position learning rate (not the route length)
    ssim_lambda=0.2, opacity_reg=0.01, scale_reg=0.01,
    lr=dict(means=1.6e-4, scales=5e-3, quats=1e-3, opacities=5e-2, sh0=2.5e-3, shN=2.5e-3 / 20, expo=1e-3, bg=1e-3),
    expo_reg=1e-2,            # pulls per-image exposure towards identity
    hood_edge=6.0, hood_rows=0.15, hood_dilate=9,   # hood: persistent-edge threshold, search band, margin px
    eval_lpips=True,
    video_scale=0.5, video_fps=15,
    # GS2 (2026-11-27): LoGeR puts the overcast sky at 9-14 m, so GS1 grew a white "ceiling" ~10 m above the road
    loger_undistort=False,    # LoGeR pixels are on the raw (distorted) grid of the official pinhole K: move them to the
                              # undistorted image and rebuild the 3-D ray with the self-calibrated K
    sky=False, sky_w=0.05,    # SegFormer sky: no sky init / depth points, rendered opacity in sky pixels pushed to 0
    sky_model='nvidia/segformer-b5-finetuned-cityscapes-1024-1024', sky_class=10, sky_erode=5, sky_dilate=5,
    depth_w=0.0, depth_pts=20000,   # relative L1 between rendered expected depth and LoGeR depth (non-sky points)
    # GS3 (2026-11-27): Track2 diverged after ~5000 steps (99th-percentile size 0.14 m -> 7.3 m, mean opacity 0.006).
    # The opacity / scale regularisers were averaged over ALL Gaussians every step; Adam rescales that tiny gradient to
    # a full-size step, so a Gaussian that is out of view most of the time is driven to zero opacity between two
    # visits and relocated by MCMC, until only huge, often-visible Gaussians are left. Track1 (3 laps of one small
    # loop, each Gaussian seen often) never showed it. Regularise only the Gaussians visible in the current view.
    # (Measured later, diag/diag_visibility.py: a LoGeR point is in the frustum within 60 m in a median 7.5 % of the
    # Track2 training images vs 18 % on Track1; the "1-2 %" first written here was a guess and too low.)
    reg_visible_only=False,
    # GS4 (2026-11-27): GS3 only delayed the Track2 divergence (99th-percentile size 0.16 m at step 4000, 0.98 m at
    # 8000). In the diverged checkpoint half of the large Gaussians sit > 100 m from the route (Track1: all < 34 m):
    # they random-walk away. MCMC adds position noise ~ covariance x lr to EVERY low-opacity Gaussian EVERY step; on a
    # long route a Gaussian is in view within 60 m in ~7.5 % of the steps (Track1 ~18 %, diag/diag_visibility.py),
    # so it diffuses with no photometric gradient to pull it back, leaves holes, the visible ones grow to fill them,
    # and noise ~ size^2 grows with them. Langevin noise belongs with a gradient step: add it only where one is taken.
    noise_visible_only=False,
    # GS5 (2026-11-27): GS4 diverged like GS3 while no Gaussian had left the route yet (far60 = 0 up to step 8000), so
    # drift is a consequence. diag/diag_big_gaussians.py: a typical Track2 Gaussian is seen from a median 106 m (one
    # long straight road: it is in the frustum from hundreds of metres back), Track1 from 15.5 m. A healthy 2.6 cm
    # Gaussian is 0.25 px at 106 m; classic rasterization dilates every 2-D footprint by 0.3 px^2 without lowering the
    # opacity, so in the (majority) far views it is drawn too big and too dense, the photometric gradient pushes the
    # opacity down, and the near views make the Gaussians grow to keep the coverage: a positive feedback. Mip-Splatting's
    # 2-D filter (gsplat rasterize_mode='antialiased') scales the opacity by the footprint ratio and removes that push.
    antialiased=False,
    # GS6 (2026-11-27): GS5 delayed the Track2 runaway by another ~3000 steps but did not stop it. Two ablations on
    # top of GS5, run side by side: (a) far views removed from training (rasterizer far plane: Gaussians further than
    # train_far metres from the camera are not drawn while training; evaluation and videos still draw everything);
    # (b) no sky-opacity loss (sky_w = 0; the sky mask still removes sky points from init and depth targets), because
    # every Track2 run had that loss and Track2 sky pixels stay 20-40 % covered while Track1 drops to ~2 %.
    train_far=0.0,            # 0 = off
    # SEG (2026-11-27): every fix so far only slowed the Track2 runaway. Is it the long route or Track2's data? Train
    # one ~200 m piece of Track2 with Track1's validated recipe (GS2_sky_depth, 30k steps, 5 M cap). Frames
    # [start, stop) of the track; hood mask and sky masks are still computed from (cached for) the whole track, the
    # pose scale too, and the 1-in-8 held-out split is counted inside the piece.
    segment=None,
    # GS7 (2026-11-27): seen from above the scene falls apart (diag/diag_topdown.py): every training camera is ~1 m above
    # the road looking forward, so 97 % of the flat Gaussians on the road stand up facing the route (a billboard looks
    # the same as a patch of road from the car) and from above they are edge-on: transparent road, swirls of streaks.
    # A fused LoGeR cloud has the right geometry (it looks right from above, 13-17 dB from the car). Use it during
    # training: per-point normals (PCA of the k nearest cloud points, planar points only), averaged into cells of
    # normal_cell metres (structure tensor, coherent cells only); every visible Gaussian inside such a cell gets
    #   L_normal = (n^T Sigma n) / trace(Sigma)   in [0, 1]
    # (its variance along the surface normal over its total variance): 0 for a disc lying in the surface, 1/2 for a
    # billboard standing on the road, 1/3 for a ball -- it flattens and aligns at once, no argmin over axes needed.
    # Applied to the Gaussians drawn in the current view whose cell has a coherent normal.
    # Normals come from each LoGeR frame's own cloud (k nearest neighbours; the fused cloud is too thick where frames
    # disagree, diag/diag_normals.py) and are averaged per cell over every normal_step-th training frame.
    normal_w=0.0,             # 0 = off
    normal_cell=0.3, normal_coherence=0.8, normal_planarity=0.25, normal_knn=32, normal_max_depth=30.0,   # diag_normals: 46 % of the opacity gets a target
    normal_step=2,
    # GS8 (2026-11-28): GS7 made 52-65 % of the road Gaussians lie flat, but from above the road still shows the
    # background through gaps: a road Gaussian has median opacity 0.033 -- from the car a grazing ray crosses dozens of
    # them, from above only a thin layer (alpha 0.90 where the cloud is dense). Nothing in the training images asks for
    # an opaque road seen from above. Pseudo views: each step one extra camera above the route (random training frame,
    # elevation topdown_elev deg, topdown_dist m from a road point up to topdown_ahead m ahead, random yaw), rendered
    # at topdown_scale; target = the fused LoGeR cloud of the training frames (5 cm voxels, >= 3 frames, small opaque
    # splats) rendered from the same camera; where the cloud is dense (alpha > 0.95):
    #   L_topdown = mean(1 - alpha_3DGS) + topdown_rgb * mean |rgb_3DGS - rgb_cloud|
    topdown_w=0.0,            # 0 = off
    topdown_rgb=0.5, topdown_scale=0.25, topdown_elev=(40.0, 90.0), topdown_dist=(8.0, 25.0),
    topdown_ahead=(0.0, 20.0), topdown_voxel=0.05, topdown_min_frames=3, topdown_step=2,
    # GS9 (2026-11-28): GS8 (w=0.1) made the road solid from above (alpha 0.86 -> 1.00 against a cloud of the held-out
    # frames, driver view unchanged), but the 40 m bird's-eye still shows streaks around the edges and a haze over
    # places no camera saw: the pseudo views only covered 8-25 m around points straight ahead of the route.
    # (a) wider pseudo views: road point up to topdown_lateral m to the side, cameras up to 45 m away;
    # (b) where the cloud is clearly empty (alpha < 0.02) and the pixel's ground point is within topdown_empty_r m of
    #     the route (there LoGeR sees everything closer than 60 m, so empty = free or never observed), push the 3DGS
    #     alpha down with weight topdown_empty_w.
    topdown_lateral=0.0, topdown_empty_w=0.0, topdown_empty_r=15.0,
    # GS9f: the empty test also fired in the gaps between the sparse cloud points of trees and punched holes in them;
    # dilate the cloud alpha by topdown_empty_dilate pixels (max filter, pseudo-view resolution) before testing
    topdown_empty_dilate=0,
)
EXPERIMENTS = {   # each entry changes one thing on top of the previous one (ablation)
    'GS1': dict(),                                                    # baseline: track01_test_2611262338
    'GS2_sky': dict(loger_undistort=True, sky=True),
    'GS2_sky_depth': dict(loger_undistort=True, sky=True, depth_w=0.05),
    'GS3_sky_depth_visreg': dict(loger_undistort=True, sky=True, depth_w=0.05, reg_visible_only=True),
    'GS4_sky_depth_visreg_visnoise': dict(loger_undistort=True, sky=True, depth_w=0.05, reg_visible_only=True,
                                          noise_visible_only=True),
    'GS5_sky_depth_visreg_aa': dict(loger_undistort=True, sky=True, depth_w=0.05, reg_visible_only=True,
                                    antialiased=True),          # GS3 + 2-D anti-aliasing (GS4's noise change dropped)
    'GS6a_aa_far60': dict(loger_undistort=True, sky=True, depth_w=0.05, reg_visible_only=True, antialiased=True,
                          train_far=60.0),
    'GS6b_aa_nosky': dict(loger_undistort=True, sky=True, depth_w=0.05, reg_visible_only=True, antialiased=True,
                          sky_w=0.0),
    'SEG_1200_1850_GS2_sky_depth': dict(loger_undistort=True, sky=True, depth_w=0.05, segment=(1200, 1850),
                                        cap_max=5_000_000, iters=30000, refine_stop=25000, init_voxel=0.10),
    # Track1's validated recipe per Track2 segment (pick the segment with --segment K, see TRACKS['02']['segments'])
    'SEG_GS2_sky_depth': dict(loger_undistort=True, sky=True, depth_w=0.05,
                              cap_max=5_000_000, iters=30000, refine_stop=25000, init_voxel=0.10),
    # the same recipe per spatial block (--block K, see TRACKS['02']['blocks'])
    'BLOCK_GS2_sky_depth': dict(loger_undistort=True, sky=True, depth_w=0.05,
                                cap_max=5_000_000, iters=30000, refine_stop=25000, init_voxel=0.10),
    # GS2_sky_depth (Track1 recipe) + surface-normal loss from the fused LoGeR cloud, two weights
    'GS7_normal_w01': dict(loger_undistort=True, sky=True, depth_w=0.05, normal_w=0.1),
    'GS7_normal_w1': dict(loger_undistort=True, sky=True, depth_w=0.05, normal_w=1.0),
    # GS7 (w=1) + top-down pseudo views supervised by the fused LoGeR cloud, two weights
    'GS8_topdown_w01': dict(loger_undistort=True, sky=True, depth_w=0.05, normal_w=1.0, topdown_w=0.1),
    'GS8_topdown_w05': dict(loger_undistort=True, sky=True, depth_w=0.05, normal_w=1.0, topdown_w=0.5),
    'GS9a_topdown_wide': dict(loger_undistort=True, sky=True, depth_w=0.05, normal_w=1.0, topdown_w=0.1,
                              topdown_ahead=(-10.0, 25.0), topdown_lateral=20.0, topdown_dist=(8.0, 45.0)),
    'GS9b_topdown_wide_empty': dict(loger_undistort=True, sky=True, depth_w=0.05, normal_w=1.0, topdown_w=0.1,
                                    topdown_ahead=(-10.0, 25.0), topdown_lateral=20.0, topdown_dist=(8.0, 45.0),
                                    topdown_empty_w=0.5),
    # GS9b cleaned the bird's-eye view but cost 0.23 dB held-out (it also erased things the cloud misses, e.g. canopy
    # edges next to the sky mask): (c) a 5x weaker empty term; (e) no empty term, pseudo views twice as wide
    'GS9c_topdown_wide_empty01': dict(loger_undistort=True, sky=True, depth_w=0.05, normal_w=1.0, topdown_w=0.1,
                                      topdown_ahead=(-10.0, 25.0), topdown_lateral=20.0, topdown_dist=(8.0, 45.0),
                                      topdown_empty_w=0.1),
    'GS9e_topdown_wider': dict(loger_undistort=True, sky=True, depth_w=0.05, normal_w=1.0, topdown_w=0.1,
                               topdown_ahead=(-20.0, 35.0), topdown_lateral=35.0, topdown_dist=(8.0, 60.0)),
    'GS9f_topdown_wider_empty_dil': dict(loger_undistort=True, sky=True, depth_w=0.05, normal_w=1.0, topdown_w=0.1,
                                         topdown_ahead=(-20.0, 35.0), topdown_lateral=35.0, topdown_dist=(8.0, 60.0),
                                         topdown_empty_w=0.1, topdown_empty_dilate=7),
    # Track2 spatial blocks (--block K) with the GS9e recipe; joined with scripts/gsplat_merge.py
    'BLOCK_GS9e_topdown_wider': dict(loger_undistort=True, sky=True, depth_w=0.05, normal_w=1.0, topdown_w=0.1,
                                     topdown_ahead=(-20.0, 35.0), topdown_lateral=35.0, topdown_dist=(8.0, 60.0),
                                     cap_max=5_000_000, iters=30000, refine_stop=25000, init_voxel=0.10),
}
DEFAULT_EXPERIMENT = 'GS3_sky_depth_visreg'   # GS2_sky_depth (Track1 ablation winner) + visible-only regularisers
C0 = 0.28209479177387814  # SH band 0 constant


# ----------------------------------------------------------------------------------------------- data

def resolve(rel):
    """Path of a project file: inputs/... and outputs/... of this project first, then midterm02/ (data, and the
    pose paths stored by runs made before the folder was split off on 2026-11-26)."""
    p = GS_ROOT / rel
    return p if p.exists() else M2 / rel


def check_inputs(track):
    man = json.load(open(GS_ROOT / 'inputs' / f'track{track}' / 'manifest.json'))
    for name, m in man.items():
        f = GS_ROOT / 'inputs' / f'track{track}' / name
        if digest(f) != m['sha256']:
            raise RuntimeError(f'{f} does not match inputs manifest; rerun scripts/copy_inputs.py on the host')
    return man


def read_result(path):
    rows = list(csv.DictReader(open(path)))
    keys = [f'm{i}{j}' for i in range(4) for j in range(4)]
    return [r['timestamp'] for r in rows], np.array([[float(r[k]) for k in keys] for r in rows]).reshape(-1, 4, 4)


def find_calibration(info):
    """The self-calibration the poses were estimated with (D2: parameters.calibration, BA: summary.bundle.calibration)."""
    for path in (('parameters', 'calibration'), ('summary', 'bundle', 'calibration')):
        o = info
        for k in path:
            o = o.get(k, {}) if isinstance(o, dict) else {}
        if isinstance(o, dict) and 'k1' in o:
            return {k: float(o[k]) for k in ('fx', 'fy', 'cx', 'cy', 'k1', 'k2')}, '.'.join(path)
    raise KeyError('no calibration with k1 in test_info')


def spatial_blocks(cams, k, margin, seed=0, iters=100):
    """Camera centres [N, 3] (metres) -> (label [N] = core block of each frame, frames [k] = sorted frame ids of each
    block: its core plus every frame within `margin` m of a core camera). k-means in the trajectory plane (top two
    principal axes), farthest-point initialisation from the camera nearest the centroid: deterministic."""
    c = cams - cams.mean(0)
    xy = c @ np.linalg.svd(c, full_matrices=False)[2][:2].T
    cen = [xy[np.argmin(((xy - xy.mean(0)) ** 2).sum(1))]]
    for _ in range(1, k):
        cen.append(xy[np.argmax(np.min([((xy - q) ** 2).sum(1) for q in cen], 0))])
    cen = np.array(cen, np.float64)
    for _ in range(iters):
        label = np.argmin(((xy[:, None] - cen[None]) ** 2).sum(-1), 1)
        new = np.array([xy[label == j].mean(0) for j in range(k)])
        if np.allclose(new, cen):
            break
        cen = new
    order = np.argsort(np.arctan2(cen[:, 1], cen[:, 0]))         # stable block numbering
    label = np.argsort(order)[label]
    from scipy.spatial import cKDTree
    frames = []
    for j in range(k):
        core = np.nonzero(label == j)[0]
        near = cKDTree(cams[core]).query(cams, distance_upper_bound=margin)[0] <= margin
        frames.append(np.nonzero(near | (label == j))[0])
    return label, frames


def umeyama_scale(src, dst):
    a, b = src - src.mean(0), dst - dst.mean(0)
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    return float(np.trace(np.diag(S) @ D) / ((a ** 2).sum() / len(src)))


def load_images(paths, maps, threads=16):
    def one(p):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        img = cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with ThreadPoolExecutor(threads) as ex:
        return list(ex.map(one, paths))


def hood_mask(imgs, valid, p):
    """Ego hood = everything below the hood edge. The hood reflects the scene, so its temporal std (~12) is not far
    from the scene's (~20); its top edge however never moves, so it is the only strong edge left in the temporal
    mean of |d/dy| (33 at the centre column vs ~1 elsewhere). Per column: strongest persistent edge in the bottom
    rows -> hood top; columns without such an edge have no hood."""
    sample = np.stack([cv2.cvtColor(imgs[i], cv2.COLOR_RGB2GRAY) for i in np.linspace(0, len(imgs) - 1, 200).astype(int)])
    gy = np.abs(np.diff(sample.astype(np.float32), axis=1)).mean(0)
    gy = np.vstack([np.zeros((1, gy.shape[1]), np.float32), gy])     # row r = edge between rows r-1 and r
    h, w = gy.shape
    y0 = int(h * (1 - p['hood_rows']))
    band = gy[y0:]
    top = y0 + band.argmax(0)
    strong = band.max(0) > p['hood_edge']
    top = np.where(strong, top, h)
    top = cv2.medianBlur(top.astype(np.float32)[None], 5)[0] if w > 5 else top   # remove single-column spikes
    hood = np.arange(h)[:, None] >= top[None, :]
    k = p['hood_dilate']
    hood = cv2.dilate(hood.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    return hood, gy


def read_ply_xyzrgb(path):
    from plyfile import PlyData
    v = PlyData.read(str(path))['vertex'].data
    return np.stack([v['x'], v['y'], v['z']], 1).astype(np.float32), np.stack([v['red'], v['green'], v['blue']], 1)


def loger_frame(path, K, cam, p, mask, sky=None):
    """One LoGeR cloud -> (u, v) in the undistorted image, depth z, camera-frame xyz, rgb; only points inside the
    valid mask, within [min_depth, max_depth] and (if a sky mask is given) not on the sky.
    loger_undistort: LoGeR back-projected the raw image with the official pinhole K (its pixels lie exactly on the raw
    grid, u 1..1436), so the raw pixel is K_off @ xyz/z; undistorting it with the self-calibration gives where the
    point is in our images, and z * K^-1 [u, v, 1] is the corrected camera-frame point."""
    xyz, rgb = read_ply_xyzrgb(path)
    z = xyz[:, 2]
    ok = (z > p['min_depth']) & (z < p['max_depth'])
    xyz, rgb, z = xyz[ok], rgb[ok], z[ok]
    if p['loger_undistort']:
        Ko = np.array([[cam['fx'], 0, cam['cx']], [0, cam['fy'], cam['cy']], [0, 0, 1]], np.float64)
        raw = np.stack([Ko[0, 0] * xyz[:, 0] / z + Ko[0, 2], Ko[1, 1] * xyz[:, 1] / z + Ko[1, 2]], 1)
        dist = np.array([cam['k1'], cam['k2'], 0, 0, 0.0])
        uv = cv2.undistortPoints(raw[:, None].astype(np.float64), K, dist, P=K)[:, 0]
        xyz = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * z, (uv[:, 1] - K[1, 2]) / K[1, 1] * z, z], 1).astype(np.float32)
    else:
        uv = np.stack([K[0, 0] * xyz[:, 0] / z + K[0, 2], K[1, 1] * xyz[:, 1] / z + K[1, 2]], 1)
    h, w = mask.shape
    ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    ok[ok] &= mask[vi[ok], ui[ok]]
    if sky is not None:
        ok[ok] &= ~sky[vi[ok], ui[ok]]
    return ui[ok], vi[ok], z[ok], xyz[ok], rgb[ok]


def sky_masks(imgs, p, cache):
    """Per-frame sky masks of the undistorted images (SegFormer-B5 Cityscapes, class 10 = sky), cached as packed bits."""
    n, (h, w) = len(imgs), imgs[0].shape[:2]
    if cache.exists():
        z = np.load(cache)
        if str(z['model']) == p['sky_model'] and int(z['n']) == n:
            return np.unpackbits(z['bits'], count=n * h * w).reshape(n, h, w).view(bool)   # no copy (Track2: 5.6 GB)
    from transformers import SegformerForSemanticSegmentation
    model = SegformerForSemanticSegmentation.from_pretrained(p['sky_model']).cuda().eval().half()
    mean = torch.tensor([0.485, 0.456, 0.406], device='cuda').view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device='cuda').view(1, 3, 1, 1)
    out = np.zeros((n, h, w), bool)
    with torch.no_grad():
        for i in range(0, n, 8):
            x = torch.from_numpy(np.stack(imgs[i:i + 8])).cuda().permute(0, 3, 1, 2).float() / 255
            logits = model(pixel_values=((x - mean) / std).half()).logits
            lab = F.interpolate(logits.float(), size=(h, w), mode='bilinear', align_corners=False).argmax(1)
            out[i:i + 8] = (lab == p['sky_class']).cpu().numpy()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, bits=np.packbits(out), model=p['sky_model'], n=n)
    del model
    torch.cuda.empty_cache()
    return out


def fused_cloud(ply_paths, frames, c2w, K, cam, mask, p, sky_of, voxel, min_frames):
    """LoGeR points of `frames` in world coordinates, fused in `voxel`-metre voxels: one vote per voxel per frame
    (colour = that frame's mean), voxel colour = mean over frames, keep voxels seen in >= min_frames frames (drops
    depth outliers and most moving objects). sky_of(i) -> sky mask of frame i or None. Returns xyz, rgb [0, 1],
    number of raw points, number of voxels before the vote."""
    kd = np.ones((p['sky_dilate'], p['sky_dilate']), np.uint8)
    keys, cols, n_raw, org = [], [], 0, None
    for i in frames:
        sky = sky_of(i)
        sky = cv2.dilate(sky.astype(np.uint8), kd) > 0 if sky is not None else None
        _, _, _, xyz, rgb = loger_frame(ply_paths[i], K, cam, p, mask, sky)
        pw = xyz @ c2w[i, :3, :3].T + c2w[i, :3, 3]
        if org is None:
            org = np.floor(c2w[:, :3, 3].min(0) / voxel).astype(np.int64) - 20000
        kk = np.floor(pw / voxel).astype(np.int64) - org
        assert kk.min() >= 0 and kk.max() < 1 << 21
        kk = (kk[:, 0] << 42) | (kk[:, 1] << 21) | kk[:, 2]
        u, inv = np.unique(kk, return_inverse=True)
        cnt_f = np.bincount(inv, minlength=len(u))
        keys.append(u)
        cols.append(np.stack([np.bincount(inv, rgb[:, c].astype(np.float64), len(u)) / cnt_f for c in range(3)],
                             1).astype(np.float32))
        n_raw += len(xyz)
    keys, cols = np.concatenate(keys), np.concatenate(cols)
    u, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    cm = np.stack([np.bincount(inv, cols[:, c], len(u)) for c in range(3)], 1) / cnt[:, None]
    keep = cnt >= min_frames
    ku = u[keep]
    vox = np.stack([(ku >> 42) & 0x1FFFFF, (ku >> 21) & 0x1FFFFF, ku & 0x1FFFFF], 1) + org
    return ((vox + 0.5) * voxel).astype(np.float32), (cm[keep] / 255.0).astype(np.float32), n_raw, len(u)


def pack_cells(c, org):
    """integer cell coordinates [N, 3] -> int64 keys (21 bits per axis after subtracting org); -1 if out of range"""
    k = c - org
    ok = ((k >= 0) & (k < 1 << 21)).all(1)
    k = k.clamp(0, (1 << 21) - 1)
    return torch.where(ok, (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2], torch.full_like(k[:, 0], -1))


def point_normals(xyz, knn, dev):
    """PCA of the knn nearest neighbours: unit normal (smallest-eigenvalue axis) and planarity lambda_min / lambda_mid."""
    from scipy.spatial import cKDTree
    _, nn = cKDTree(xyz).query(xyz, k=knn, workers=-1)
    X = torch.from_numpy(np.ascontiguousarray(xyz, dtype=np.float32)).to(dev)
    nrm = torch.empty(len(xyz), 3, device=dev)
    pl = torch.empty(len(xyz), device=dev)
    for s0 in range(0, len(xyz), 500_000):
        q = X[torch.from_numpy(nn[s0:s0 + 500_000]).to(dev)]
        q = q - q.mean(1, keepdim=True)
        ev, evec = torch.linalg.eigh(q.transpose(1, 2) @ q / q.shape[1])        # ascending eigenvalues
        nrm[s0:s0 + 500_000] = evec[:, :, 0]
        pl[s0:s0 + 500_000] = ev[:, 0] / ev[:, 1].clamp_min(1e-12)
    return X, nrm, pl


def frame_normals(ply_paths, frames, c2w, K, cam, mask, p, sky_of, dev):
    """World points + normals of the planar LoGeR points of each frame, normals from the frame's own cloud: one
    LoGeR frame is a smooth depth map, while the fused cloud of many frames is centimetres thick where frames
    disagree (diag/diag_normals.py), which hides the planes."""
    kd = np.ones((p['sky_dilate'], p['sky_dilate']), np.uint8)
    P, N_, n_all = [], [], 0
    for i in frames:
        sky = sky_of(i)
        sky = cv2.dilate(sky.astype(np.uint8), kd) > 0 if sky is not None else None
        _, _, z, xyz, _ = loger_frame(ply_paths[i], K, cam, p, mask, sky)
        xyz = xyz[z < p['normal_max_depth']]
        n_all += len(xyz)
        if len(xyz) < 4 * p['normal_knn']:
            continue
        X, nrm, pl = point_normals(xyz, p['normal_knn'], dev)
        keep = pl < p['normal_planarity']
        R = torch.tensor(c2w[i, :3, :3], dtype=torch.float32, device=dev)
        t = torch.tensor(c2w[i, :3, 3], dtype=torch.float32, device=dev)
        P.append(X[keep] @ R.T + t)
        N_.append(nrm[keep] @ R.T)
    P, N_ = torch.cat(P), torch.cat(N_)
    return P, N_, dict(points=n_all, planar=len(P))


def normal_grid(P, N_, p, dev):
    """Cells of normal_cell metres: main axis of the structure tensor sum n n^T of the planar points in the cell
    (sign-free average), kept if coherence lambda_max / trace >= normal_coherence and >= 3 points.
    Returns sorted cell keys, unit normals, origin, stats."""
    cell = torch.floor(P / p['normal_cell']).long()
    org = cell.min(0).values - 2
    keys = pack_cells(cell, org)
    uk, inv = torch.unique(keys, return_inverse=True)
    T = torch.zeros(len(uk), 9, device=dev).index_add_(0, inv, (N_[:, :, None] * N_[:, None, :]).reshape(-1, 9))
    cnt = torch.zeros(len(uk), device=dev).index_add_(0, inv, torch.ones(len(inv), device=dev))
    ev, evec = torch.linalg.eigh(T.view(-1, 3, 3))
    coh = ev[:, 2] / ev.sum(1).clamp_min(1e-12)
    ok = (coh >= p['normal_coherence']) & (cnt >= 3)
    return uk[ok], evec[ok][:, :, 2], org, dict(cells=int(len(uk)), coherent_cells=int(ok.sum()))


def cloud_splats(xyz, rgb, voxel, dev):
    """A fused cloud as small opaque isotropic splats (degree-0 colour), for rendering it like a 3DGS model."""
    M = len(xyz)
    return dict(means=torch.tensor(xyz, device=dev), quats=torch.tensor([[1., 0, 0, 0]], device=dev).repeat(M, 1),
                scales=torch.full((M, 3), math.log(voxel * 0.6), device=dev), opacities=torch.full((M,), 4.0, device=dev),
                sh0=((torch.tensor(rgb, device=dev) - 0.5) / C0)[:, None], shN=torch.zeros(M, 0, 3, device=dev))


def route_frames(c2w, half=50):
    """Per frame: up (camera -y averaged over +-half frames), horizontal forward, right."""
    n = len(c2w)
    cs = np.cumsum(np.vstack([np.zeros(3), -c2w[:, :3, 1]]), 0)
    lo, hi = np.clip(np.arange(n) - half, 0, n), np.clip(np.arange(n) + half + 1, 0, n)
    up = cs[hi] - cs[lo]
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    f = c2w[:, :3, 2] - up * (c2w[:, :3, 2] * up).sum(1, keepdims=True)
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    return up, f, np.cross(-up, f)


def road_height(xyz, c2w, up, fwd, n_samp=60):
    """Camera height above the road: median height of the cloud points below a spot 4 m ahead of sampled cameras."""
    from scipy.spatial import cKDTree
    tree = cKDTree(xyz)
    hs = []
    for i in np.linspace(0, len(c2w) - 1, n_samp).astype(int):
        idx = tree.query_ball_point(c2w[i, :3, 3] + 4.0 * fwd[i], r=2.5)
        if len(idx) < 20:
            continue
        h = (xyz[idx] - c2w[i, :3, 3]) @ up[i]
        h = h[h < -0.3]
        if len(h) >= 10:
            hs.append(float(np.median(h)))
    return -float(np.median(hs)) if hs else 1.0


def look_at(C, T, right):
    """c2w of a camera at C looking at T; image x along `right` (camera axes x right, y down, z forward)."""
    z = (T - C) / np.linalg.norm(T - C)
    x = right - z * (right @ z)
    x /= np.linalg.norm(x)
    m = np.eye(4)
    m[:3, :3] = np.stack([x, np.cross(z, x), z], 1)
    m[:3, 3] = C
    return m


def quat_to_rot(q):
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def init_points(ply_paths, c2w, K, cam, mask, p, sky=None):
    pts, cols = [], []
    k = np.ones((p['sky_dilate'], p['sky_dilate']), np.uint8)
    for i in range(0, len(ply_paths), p['init_step']):
        sk = cv2.dilate(sky[i].astype(np.uint8), k) > 0 if sky is not None else None
        _, _, _, xyz, rgb = loger_frame(ply_paths[i], K, cam, p, mask, sk)
        R, t = c2w[i, :3, :3], c2w[i, :3, 3]
        pts.append(xyz @ R.T + t)
        cols.append(rgb)
    pts, cols = np.concatenate(pts), np.concatenate(cols)
    key = np.floor(pts / p['init_voxel']).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    return pts[first], cols[first], len(pts)


# ----------------------------------------------------------------------------------------------- model

def make_splats(pts, cols, n_images, p, dev):
    from scipy.spatial import cKDTree
    d, _ = cKDTree(pts).query(pts, k=4)
    dist = np.sqrt((d[:, 1:] ** 2).mean(1)).clip(1e-3, 1.0)
    n = len(pts)
    sh_k = (p['sh_degree'] + 1) ** 2 - 1
    params = {
        'means': torch.tensor(pts, dtype=torch.float32),
        'scales': torch.log(torch.tensor(dist, dtype=torch.float32) * p['init_scale'])[:, None].repeat(1, 3),
        'quats': F.normalize(torch.randn(n, 4), dim=-1),
        'opacities': torch.logit(torch.full((n,), p['init_opacity'])),
        'sh0': ((torch.tensor(cols, dtype=torch.float32) / 255.0 - 0.5) / C0)[:, None, :],
        'shN': torch.zeros(n, sh_k, 3),
    }
    splats = torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(dev)) for k, v in params.items()})
    lr = p['lr']
    lrs = dict(means=lr['means'] * p['scene_scale'], scales=lr['scales'], quats=lr['quats'],
               opacities=lr['opacities'], sh0=lr['sh0'], shN=lr['shN'])
    opt = {k: torch.optim.Adam([{'params': splats[k], 'lr': lrs[k], 'name': k}], eps=1e-15) for k in splats}
    expo = torch.nn.Parameter(torch.zeros(n_images, 6, device=dev))       # log-gain RGB, bias RGB
    bg = torch.nn.Parameter(torch.zeros(3, device=dev))                   # logit of the background colour
    extra = torch.optim.Adam([{'params': [expo], 'lr': lr['expo']}, {'params': [bg], 'lr': lr['bg']}], eps=1e-15)
    return splats, opt, expo, bg, extra, lrs['means']


def render(splats, viewmat, K, w, h, sh_deg, bg, mode='RGB', aa=False, far=0.0):
    from gsplat import rasterization
    colors = torch.cat([splats['sh0'], splats['shN']], 1)
    out, alpha, info = rasterization(
        means=splats['means'], quats=splats['quats'], scales=torch.exp(splats['scales']),
        opacities=torch.sigmoid(splats['opacities']), colors=colors,
        viewmats=viewmat[None], Ks=K[None], width=w, height=h, sh_degree=sh_deg,
        backgrounds=torch.sigmoid(bg)[None], render_mode=mode, packed=False,
        rasterize_mode='antialiased' if aa else 'classic', far_plane=far if far > 0 else 1e10)
    return out[0], alpha[0], info


@torch.no_grad()
def inject_noise_visible(splats, vis, scaler):
    """gsplat's MCMC position noise (strategy/ops.py inject_noise_to_position), applied only to the Gaussians in vis."""
    from gsplat import quat_scale_to_covar_preci
    idx = torch.nonzero(vis).squeeze(1)
    if idx.numel() == 0:
        return
    opa = torch.sigmoid(splats['opacities'][idx])
    cov, _ = quat_scale_to_covar_preci(splats['quats'][idx], torch.exp(splats['scales'][idx]),
                                       compute_covar=True, compute_preci=False, triu=False)
    gate = 1 / (1 + torch.exp(-100 * ((1 - opa) - 0.995)))         # ~1 for nearly transparent Gaussians, ~0 otherwise
    noise = torch.randn(len(idx), 3, device=idx.device) * gate[:, None] * scaler
    splats['means'].data.index_add_(0, idx, torch.einsum('bij,bj->bi', cov, noise))


@torch.no_grad()
def route_distance(means, cam_c, n=20000):
    """Distance of ~n sampled Gaussians to the nearest camera centre: Gaussians drifting away from the route."""
    d = torch.cdist(means[::max(1, len(means) // n)], cam_c).min(1).values
    return dict(route_dist_median=float(d.median()), far60_frac=float((d > 60).float().mean()))


def apply_expo(img, e):
    return img * torch.exp(e[:3]) + e[3:]


def ssim(a, b, mask=None, win=11, sigma=1.5):
    """a, b: [H, W, 3] in [0, 1]. Gaussian-window SSIM, mean over (masked) pixels."""
    x, y = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    g = torch.exp(-(torch.arange(win, device=a.device) - win // 2) ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()).to(a.dtype)
    k = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)
    f = lambda t: F.conv2d(t, k, padding=win // 2, groups=3)  # noqa: E731
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    m = m.mean(1)[0]
    return m[mask].mean() if mask is not None else m.mean()


def save_ply(splats, path):
    """Standard 3DGS PLY (x y z nx ny nz f_dc_* f_rest_* opacity scale_* rot_*) readable by common 3DGS viewers."""
    from plyfile import PlyData, PlyElement
    m = splats['means'].detach().cpu().numpy()
    dc = splats['sh0'].detach().cpu().numpy().reshape(len(m), -1)
    rest = splats['shN'].detach().transpose(1, 2).cpu().numpy().reshape(len(m), -1)   # channel-major like 3DGS
    op = splats['opacities'].detach().cpu().numpy()[:, None]
    sc = splats['scales'].detach().cpu().numpy()
    rq = F.normalize(splats['quats'].detach(), dim=-1).cpu().numpy()
    names = ['x', 'y', 'z', 'nx', 'ny', 'nz'] + [f'f_dc_{i}' for i in range(dc.shape[1])] + \
        [f'f_rest_{i}' for i in range(rest.shape[1])] + ['opacity'] + [f'scale_{i}' for i in range(3)] + \
        [f'rot_{i}' for i in range(4)]
    el = np.empty(len(m), dtype=[(n, 'f4') for n in names])
    # fill column by column: a list of per-Gaussian tuples needs ~2 KB each (Track2, 15 M -> OOM-killed at 50 GB)
    cols = [m, np.zeros_like(m), dc, rest, op, sc, rq]
    k = 0
    for c in cols:
        for j in range(c.shape[1]):
            el[names[k]] = c[:, j]
            k += 1
    PlyData([PlyElement.describe(el, 'vertex')]).write(str(path))


# ----------------------------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--track', choices=sorted(TRACKS))
    ap.add_argument('--experiment', default=DEFAULT_EXPERIMENT, choices=sorted(EXPERIMENTS))
    ap.add_argument('--iters', type=int, default=None, help='override PARAMS["iters"] (smoke tests)')
    ap.add_argument('--stop-at', type=int, default=None, help='debug: keep the full schedule but stop training at this step')
    ap.add_argument('--render-only', default=None, help='existing run dir with ckpt.pt: only re-render videos')
    ap.add_argument('--segment', type=int, default=None, help="train only TRACKS[track]['segments'][K]")
    ap.add_argument('--block', type=int, default=None, help="train only spatial block K of TRACKS[track]['blocks']")
    a = ap.parse_args()
    p = dict(PARAMS)
    if a.track:
        p.update(TRACKS[a.track].get('params', {}))
    p.update(EXPERIMENTS[a.experiment])
    if a.segment is not None:
        p['segment'] = tuple(TRACKS[a.track]['segments'][a.segment])
        p['segment_index'] = a.segment
    if a.iters:
        p['iters'] = a.iters
        p['refine_stop'] = min(p['refine_stop'], int(a.iters * 0.8))
    dev = torch.device('cuda')
    torch.manual_seed(p['seed'])
    np.random.seed(p['seed'])
    t_all = time.time()
    timings = {}

    if a.render_only:
        run = Path(a.render_only)
        ck = torch.load(run / 'ckpt.pt', map_location=dev)
        a.track, p = ck['track'], {**PARAMS, **ck['params']}
    cfg = TRACKS[a.track]
    data = M2 / cfg['data']
    inputs_manifest = check_inputs(a.track) if not a.render_only else None

    # 1. poses -> ~metres
    ts, c2w = read_result(resolve(cfg['poses']))
    ts_ref, c2w_ref = read_result(resolve(cfg['metric_ref']))
    assert ts == ts_ref, 'metric reference has different timestamps'
    scale = umeyama_scale(c2w[:, :3, 3], c2w_ref[:, :3, 3])
    c2w = c2w.copy()
    c2w[:, :3, 3] *= scale
    info_src = json.load(open(resolve(cfg['calib'])))
    cal, cal_key = find_calibration(info_src)
    K = np.array([[cal['fx'], 0, cal['cx']], [0, cal['fy'], cal['cy']], [0, 0, 1]], np.float64)
    cam = json.load(open(data / 'camera_info.json'))
    cam.update(k1=cal['k1'], k2=cal['k2'])    # LoGeR raw grid -> undistorted image uses the same self-calibration
    w, h = int(cam['width']), int(cam['height'])
    n = len(ts)
    ts_all = ts
    sel = None                        # global frame ids of a segment / block run
    if p['segment'] is not None:
        sel = np.arange(*p['segment'])
    if a.block is not None:
        b = TRACKS[a.track]['blocks']
        label, frames = spatial_blocks(c2w[:, :3, 3], b['k'], b['margin'], b['seed'])
        sel = frames[a.block]
        p.update(block=dict(b, index=a.block, n_core=int((label == a.block).sum())))
    if sel is not None:               # split, plys, videos follow ts / c2w; held-out = every 8th GLOBAL frame
        p['frames'] = [int(i) for i in sel]
        ts, c2w = [ts[i] for i in sel], c2w[sel]
        n = len(ts)
        print(f'frames: {n} of {len(ts_all)} ({sel[0]}..{sel[-1]}, {len(np.split(sel, np.nonzero(np.diff(sel) > 1)[0] + 1))} runs)', flush=True)
    gid = np.asarray(sel) if sel is not None else np.arange(n)
    test = gid % p['test_every'] == 0
    train_ids, test_ids = np.nonzero(~test)[0], np.nonzero(test)[0]

    # 2. images + masks
    t0 = time.time()
    dist = np.array([cal['k1'], cal['k2'], 0, 0, 0.0])
    maps = cv2.initUndistortRectifyMap(K, dist, None, K, (w, h), cv2.CV_32FC1)
    valid = cv2.remap(np.full((h, w), 255, np.uint8), maps[0], maps[1], cv2.INTER_NEAREST,
                      borderMode=cv2.BORDER_CONSTANT) == 255
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    imgs = load_images([data / 'images' / f'{t}.jpg' for t in ts], maps)
    if sel is None:
        hood, std = hood_mask(imgs, valid, p)
    else:                             # the same 200 frames of the whole track as a full-track run -> same hood mask
        hood, std = hood_mask(load_images([data / 'images' / f'{ts_all[i]}.jpg'
                                           for i in np.linspace(0, len(ts_all) - 1, 200).astype(int)], maps), valid, p)
    mask_np = valid & ~hood
    timings['load_images'] = time.time() - t0
    sky_np = None
    if p['sky'] and not a.render_only:
        t0 = time.time()
        sky_cache = GS_ROOT / 'outputs' / 'cache' / 'sky' / f'track{a.track}_{digest(resolve(cfg["calib"]))[:12]}.npz'
        if sel is None:
            sky_np = sky_masks(imgs, p, sky_cache)
        else:                         # slice the whole-track cache (frame i = bits [i*h*w, (i+1)*h*w), h*w % 8 == 0)
            z = np.load(sky_cache)
            assert str(z['model']) == p['sky_model'] and int(z['n']) == len(ts_all) and (h * w) % 8 == 0
            fb = h * w // 8
            bits = z['bits']
            b = np.concatenate([bits[i * fb:(i + 1) * fb] for i in sel])
            sky_np = np.unpackbits(b).reshape(n, h, w).view(bool)
        timings['sky_masks'] = time.time() - t0
        print(f'sky masks: {sky_np.mean():.3f} of pixels are sky', flush=True)
    gt = torch.empty((n, h, w, 3), dtype=torch.uint8, device=dev)    # uint8 [N, H, W, 3] on the GPU, filled one by one
    for k_ in range(n):                                               # (np.stack would double host RAM: Track2 17 GB)
        gt[k_] = torch.from_numpy(imgs[k_])
        imgs[k_] = None
    del imgs
    mask = torch.from_numpy(mask_np).to(dev)
    Kt = torch.tensor(K, dtype=torch.float32, device=dev)
    viewmats = torch.linalg.inv(torch.tensor(c2w, dtype=torch.float32, device=dev))

    if not a.render_only:
        run = create_run('full' if not (a.iters or a.stop_at) else 'test', a.track, root=GS_ROOT)
    out = run
    (out / 'analysis').mkdir(exist_ok=True)
    (out / 'renders').mkdir(exist_ok=True)
    (out / 'videos').mkdir(exist_ok=True)
    cv2.imwrite(str(out / 'analysis' / 'mask.png'), (mask_np * 255).astype(np.uint8))

    if a.render_only:
        splats = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in ck['splats'].items()})
        expo, bg = ck['expo'].to(dev), ck['bg'].to(dev)
    else:
        # 3. init
        t0 = time.time()
        plys = [data / 'raw_ply' / f'{t}.ply' for t in ts]
        pts, cols, n_raw = init_points(plys, c2w, K, cam, mask_np, p, sky_np)
        timings['init_points'] = time.time() - t0
        sky_core = None
        if sky_np is not None:      # conservative interior of the sky for the opacity loss
            ke = np.ones((p['sky_erode'], p['sky_erode']), np.uint8)
            sky_core = torch.empty((n, h, w), dtype=torch.bool, device=dev)
            for k_ in range(n):
                sky_core[k_] = torch.from_numpy((cv2.erode(sky_np[k_].astype(np.uint8), ke) > 0) & mask_np)
        dep = None
        if p['depth_w'] > 0:        # LoGeR depth targets of every training frame (non-sky, valid pixels)
            t0 = time.time()
            rng_d = np.random.default_rng(p['seed'])
            kd = np.ones((p['sky_dilate'], p['sky_dilate']), np.uint8)
            P_ = p['depth_pts']
            dep_uv = np.zeros((n, P_, 2), np.int64)
            dep_z = np.zeros((n, P_), np.float32)
            dep_n = np.zeros(n, np.int64)
            for i in train_ids:
                sk = cv2.dilate(sky_np[i].astype(np.uint8), kd) > 0 if sky_np is not None else None
                ui, vi, z, _, _ = loger_frame(plys[i], K, cam, p, mask_np, sk)
                sel = rng_d.permutation(len(z))[:P_]
                dep_uv[i, :len(sel)] = np.stack([vi[sel], ui[sel]], 1)
                dep_z[i, :len(sel)] = z[sel]
                dep_n[i] = len(sel)
            dep = (torch.from_numpy(dep_uv).to(dev), torch.from_numpy(dep_z).to(dev), dep_n)
            timings['depth_targets'] = time.time() - t0
            print(f'depth targets: median {int(np.median(dep_n[train_ids]))} points per training frame', flush=True)
        ngrid = None
        if p['normal_w'] > 0:       # surface normals of the fused LoGeR cloud of the training frames (GS7)
            t0 = time.time()
            P_n, N_n, nst = frame_normals(plys, train_ids[::p['normal_step']], c2w, K, cam, mask_np, p,
                                          lambda i: sky_np[i] if sky_np is not None else None, dev)
            nk, nv, norg, gst = normal_grid(P_n, N_n, p, dev)
            ngrid = (nk, nv, norg)
            nst.update(gst, seconds=time.time() - t0)
            timings['normal_grid'] = nst['seconds']
            print('normal grid:', json.dumps(nst), flush=True)
            del P_n, N_n
        tdc = None
        if p['topdown_w'] > 0:      # fused cloud of the training frames as the top-down target (GS8)
            t0 = time.time()
            cx, crgb, c_raw, c_vox = fused_cloud(plys, train_ids[::p['topdown_step']], c2w, K, cam, mask_np, p,
                                                 lambda i: sky_np[i] if sky_np is not None else None,
                                                 p['topdown_voxel'], p['topdown_min_frames'])
            ups, fwds, rights = route_frames(c2w)
            hcam = road_height(cx, c2w, ups, fwds)
            st_ = max(1, int(round(1 / p['topdown_scale'])))
            tdc = dict(splats=cloud_splats(cx, crgb, p['topdown_voxel'], dev), up=ups, fwd=fwds, right=rights,
                       hcam=hcam, w=w // st_, h=h // st_,
                       route=torch.tensor(c2w[::5, :3, 3] - hcam * ups[::5], dtype=torch.float32, device=dev))
            Ktd = torch.tensor(K, dtype=torch.float32, device=dev)
            Ktd[:2] /= st_
            timings['topdown_cloud'] = time.time() - t0
            print(f'top-down target: {c_raw} LoGeR points -> {c_vox} voxels -> {len(cx)} seen in >= '
                  f'{p["topdown_min_frames"]} frames; camera {hcam:.2f} m above the road; '
                  f'{tdc["w"]}x{tdc["h"]} px ({timings["topdown_cloud"]:.0f} s)', flush=True)
            del cx, crgb
        del sky_np
        print(f'init: {n_raw} LoGeR points -> {len(pts)} after {p["init_voxel"]} m voxels; pose scale {scale:.4f}', flush=True)
        n_init = len(pts)
        splats, opt, expo, bg, extra, means_lr = make_splats(pts, cols, n, p, dev)

        # 4. train
        from gsplat.strategy import MCMCStrategy
        # MCMC position noise scales with covariance [m^2] x means lr [m]: the default 5e5 assumes a unit-size scene,
        # so divide by scene_scale^2 (same as running the default in scene units).
        noise_lr = 5e5 / p['scene_scale'] ** 2
        strategy = MCMCStrategy(cap_max=p['cap_max'], noise_lr=0.0 if p['noise_visible_only'] else noise_lr,
                                refine_start_iter=p['refine_start'],
                                refine_stop_iter=p['refine_stop'], refine_every=p['refine_every'])
        strategy.check_sanity(splats, opt)
        state = strategy.initialize_state()
        sched = torch.optim.lr_scheduler.ExponentialLR(opt['means'], gamma=0.01 ** (1.0 / p['iters']))
        log = []
        cam_c = torch.tensor(c2w[::2, :3, 3], dtype=torch.float32, device=dev)   # route, for the drift statistic
        t0 = time.time()
        rng = np.random.default_rng(p['seed'])
        rng_td = np.random.default_rng(p['seed'] + 7)          # top-down pseudo views (own stream: same frame order)
        order = rng.permutation(train_ids)
        mf = mask[..., None].float()
        for step in range(min(p['iters'], a.stop_at or p['iters'])):
            if step % len(order) == 0 and step:
                order = rng.permutation(train_ids)
            i = int(order[step % len(order)])
            sh_deg = min(step // p['sh_every'], p['sh_degree'])
            out_, alpha, info = render(splats, viewmats[i], Kt, w, h, sh_deg, bg, mode='RGB+ED' if dep is not None else 'RGB',
                                     aa=p['antialiased'], far=p['train_far'])
            img = apply_expo(out_[..., :3], expo[i])
            target = gt[i].float() / 255.0
            l1 = ((img - target).abs() * mf).sum() / (mf.sum() * 3)
            ss = ssim(img * mf, target * mf, mask)
            loss = (1 - p['ssim_lambda']) * l1 + p['ssim_lambda'] * (1 - ss)
            vis = (info['radii'][0] > 0).all(-1).detach()                  # [N] Gaussians drawn in this view
            if p['reg_visible_only']:
                o_reg = torch.sigmoid(splats['opacities'][vis]).mean() if vis.any() else torch.zeros((), device=dev)
                s_reg = torch.exp(splats['scales'][vis]).mean() if vis.any() else torch.zeros((), device=dev)
            else:
                o_reg, s_reg = torch.sigmoid(splats['opacities']).mean(), torch.exp(splats['scales']).mean()
            loss = loss + p['opacity_reg'] * o_reg + p['scale_reg'] * s_reg + p['expo_reg'] * (expo[i] ** 2).mean()
            l_sky = l_dep = l_nrm = l_td = torch.zeros((), device=dev)
            n_tgt = 0
            if sky_core is not None and p['sky_w'] > 0 and sky_core[i].any():
                l_sky = alpha[..., 0][sky_core[i]].mean()
                loss = loss + p['sky_w'] * l_sky
            if dep is not None and dep[2][i] > 0:
                yx, zt = dep[0][i, :dep[2][i]], dep[1][i, :dep[2][i]]
                d_r, a_r = out_[..., 3][yx[:, 0], yx[:, 1]], alpha[..., 0][yx[:, 0], yx[:, 1]].detach()
                wgt = (a_r > 0.5).float()
                l_dep = ((d_r - zt).abs() / zt * wgt).sum() / wgt.sum().clamp_min(1)
                loss = loss + p['depth_w'] * l_dep
            if ngrid is not None:       # GS7: variance along the cloud surface normal / total variance
                with torch.no_grad():
                    vi_ = torch.nonzero(vis)[:, 0]
                    kq = pack_cells(torch.floor(splats['means'][vi_] / p['normal_cell']).long(), ngrid[2])
                    pos = torch.searchsorted(ngrid[0], kq).clamp(max=len(ngrid[0]) - 1)
                    hit = (ngrid[0][pos] == kq) & (kq >= 0)
                    gi_, nt_ = vi_[hit], ngrid[1][pos[hit]]
                    n_tgt = len(gi_)
                if n_tgt:
                    Rg = quat_to_rot(splats['quats'][gi_])
                    s2 = torch.exp(2 * splats['scales'][gi_])
                    proj = torch.einsum('nik,ni->nk', Rg, nt_)
                    l_nrm = ((s2 * proj ** 2).sum(1) / s2.sum(1)).mean()
                    loss = loss + p['normal_w'] * l_nrm
            if tdc is not None:         # GS8: a camera above the route, target = the fused cloud seen from there
                j = int(train_ids[rng_td.integers(len(train_ids))])
                el = math.radians(rng_td.uniform(*p['topdown_elev']))
                dd = rng_td.uniform(*p['topdown_dist'])
                yaw = rng_td.uniform(0, 2 * math.pi)
                up_, f_, r_ = tdc['up'][j], tdc['fwd'][j], tdc['right'][j]
                T = (c2w[j, :3, 3] + rng_td.uniform(*p['topdown_ahead']) * f_ - tdc['hcam'] * up_
                     + rng_td.uniform(-p['topdown_lateral'], p['topdown_lateral']) * r_)
                fy = math.cos(yaw) * f_ + math.sin(yaw) * r_
                Cc = T - dd * math.cos(el) * fy + dd * math.sin(el) * up_
                vm_td = torch.linalg.inv(torch.tensor(look_at(Cc, T, np.cross(-up_, fy)), dtype=torch.float32, device=dev))
                with torch.no_grad():
                    c_rgb, c_a, _ = render(tdc['splats'], vm_td, Ktd, tdc['w'], tdc['h'], 0, bg.detach())
                mk = c_a[..., 0] > 0.95
                if mk.any():
                    g_rgb, g_a, _ = render(splats, vm_td, Ktd, tdc['w'], tdc['h'], sh_deg, bg.detach(), aa=p['antialiased'])
                    l_td = (1 - g_a[..., 0][mk]).mean() + p['topdown_rgb'] * (g_rgb[mk] - c_rgb[mk]).abs().mean()
                    if p['topdown_empty_w'] > 0:      # GS9b: empty cloud near the route -> transparent
                        with torch.no_grad():
                            Rc = vm_td.inverse()
                            yy, xx = torch.meshgrid(torch.arange(tdc['h'], device=dev), torch.arange(tdc['w'], device=dev),
                                                    indexing='ij')
                            ray = torch.stack([(xx + 0.5 - Ktd[0, 2]) / Ktd[0, 0], (yy + 0.5 - Ktd[1, 2]) / Ktd[1, 1],
                                               torch.ones_like(xx, dtype=torch.float32)], -1) @ Rc[:3, :3].T
                            upt = torch.tensor(up_, dtype=torch.float32, device=dev)
                            Tt = torch.tensor(T, dtype=torch.float32, device=dev)
                            lam = ((Tt - Rc[:3, 3]) @ upt) / (ray @ upt).clamp(max=-1e-3)   # ray hits the road plane
                            gp = Rc[:3, 3] + lam[..., None] * ray
                            dr = torch.cdist(gp.view(-1, 3), tdc['route']).min(1).values.view(tdc['h'], tdc['w'])
                            ca_ = c_a[..., 0]
                            if p['topdown_empty_dilate'] > 0:
                                kk_ = 2 * p['topdown_empty_dilate'] + 1
                                ca_ = F.max_pool2d(ca_[None, None], kk_, stride=1, padding=kk_ // 2)[0, 0]
                            me = (ca_ < 0.02) & (dr < p['topdown_empty_r']) & (lam > 0)
                        if me.any():
                            l_td = l_td + p['topdown_empty_w'] * g_a[..., 0][me].mean()
                    loss = loss + p['topdown_w'] * l_td
            strategy.step_pre_backward(splats, opt, state, step, info)
            loss.backward()
            for o in opt.values():
                o.step()
                o.zero_grad(set_to_none=True)
            extra.step()
            extra.zero_grad(set_to_none=True)
            sched.step()
            strategy.step_post_backward(splats, opt, state, step, info, lr=sched.get_last_lr()[0])
            if p['noise_visible_only']:      # MCMC may have appended Gaussians (not drawn in this view)
                vis = torch.cat([vis, vis.new_zeros(len(splats['means']) - len(vis))])
                inject_noise_visible(splats, vis, sched.get_last_lr()[0] * noise_lr)
            if step % 100 == 0 or step == p['iters'] - 1 or step == (a.stop_at or 0) - 1:
                with torch.no_grad():
                    psnr = -10 * torch.log10((((img.clamp(0, 1) - target) ** 2) * mf).sum() / (mf.sum() * 3))
                log.append(dict(step=step, loss=float(loss), l1=float(l1), ssim=float(ss), psnr=float(psnr),
                                sky_alpha=float(l_sky), depth_rel=float(l_dep), normal=float(l_nrm), topdown=float(l_td),
                                normal_targets=n_tgt / max(1, int(vis.sum())),
                                scale_mean=float(torch.exp(splats['scales']).mean()), scale_p99=float(torch.quantile(
                                    torch.exp(splats['scales'].detach()).max(1).values[::97], 0.99)),
                                opacity_mean=float(torch.sigmoid(splats['opacities']).mean()),
                                **route_distance(splats['means'].detach(), cam_c),
                                expo_abs=float(expo.detach().abs().mean()), lr_means=float(sched.get_last_lr()[0]),
                                n_gauss=len(splats['means']), sh_deg=sh_deg, elapsed_s=time.time() - t0))
                if step % 1000 == 0:
                    print(f'step {step:6d} loss {float(loss):.4f} psnr {float(psnr):.2f} '
                          f'gaussians {len(splats["means"])} {time.time() - t0:.0f}s | l1 {float(l1):.4f} ssim {float(ss):.3f} '
                          f'sky {float(l_sky):.3f} depth {float(l_dep):.3f} normal {float(l_nrm):.3f} ({n_tgt}) topdown {float(l_td):.3f} scale_p99 {log[-1]["scale_p99"]:.3f} '
                          f'opa {log[-1]["opacity_mean"]:.3f} far60 {log[-1]["far60_frac"]:.3f}', flush=True)
        timings['train'] = time.time() - t0
        with open(out / 'train_log.csv', 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(log[0]))
            wr.writeheader()
            wr.writerows(log)
        torch.save(dict(track=a.track, params=p, splats={k: v.detach() for k, v in splats.items()},
                        expo=expo.detach(), bg=bg.detach(), scale=scale), out / 'ckpt.pt')
        save_ply(splats, out / 'splats.ply')

    # 5. eval on held-out frames
    t0 = time.time()
    lp = None
    if p['eval_lpips']:
        import lpips
        lp = lpips.LPIPS(net='alex', verbose=False).to(dev)
    rows = []
    rows_y, rows_x = np.nonzero(mask_np)
    crop = (slice(rows_y.min(), rows_y.max() + 1), slice(rows_x.min(), rows_x.max() + 1))
    tr_sorted = np.sort(train_ids)
    with torch.no_grad():
        for k, i in enumerate(test_ids):
            j = np.searchsorted(tr_sorted, i)
            nb = [tr_sorted[max(j - 1, 0)], tr_sorted[min(j, len(tr_sorted) - 1)]]
            e = expo[nb].mean(0)
            raw, _, _ = render(splats, viewmats[i], Kt, w, h, p['sh_degree'], bg, aa=p['antialiased'])
            target = gt[i].float() / 255.0
            res = {'idx': int(i), 'timestamp': ts[i]}
            for name, im in (('nb', apply_expo(raw, e)), ('id', raw)):
                im = im.clamp(0, 1)
                mse = (((im - target) ** 2) * mask[..., None]).sum() / (mask.sum() * 3)
                res[f'psnr_{name}'] = float(-10 * torch.log10(mse))
                res[f'ssim_{name}'] = float(ssim(im, target, mask))
                if lp is not None:
                    a_ = (im[crop] * mask[crop][..., None]).permute(2, 0, 1)[None] * 2 - 1
                    b_ = (target[crop] * mask[crop][..., None]).permute(2, 0, 1)[None] * 2 - 1
                    res[f'lpips_{name}'] = float(lp(a_, b_))
            rows.append(res)
            if k % max(1, len(test_ids) // 12) == 0:
                im = apply_expo(raw, e).clamp(0, 1)
                err = ((im - target).abs().mean(-1) * mask).clamp(0, 0.25) / 0.25
                errc = cv2.applyColorMap((err.cpu().numpy() * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                trio = np.concatenate([(target.cpu().numpy() * 255).astype(np.uint8)[..., ::-1],
                                       (im.cpu().numpy() * 255).astype(np.uint8)[..., ::-1], errc], 1)
                cv2.imwrite(str(out / 'renders' / f'test_{i:05d}_gt_render_err.jpg'), trio, [cv2.IMWRITE_JPEG_QUALITY, 90])
    timings['eval'] = time.time() - t0
    with open(out / 'metrics_test.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    metrics = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ('idx', 'timestamp')}
    print('test metrics:', json.dumps(metrics), flush=True)

    # 6. videos: (a) held-out + train views along the route, GT | render ; (b) novel view: raised, pitched-down camera
    t0 = time.time()
    import imageio
    vs = p['video_scale']
    wv, hv = int(w * vs) // 2 * 2, int(h * vs) // 2 * 2
    Kv = Kt.clone()
    Kv[:2] *= vs
    step_v = max(1, n // 900)
    with torch.no_grad():
        wr = imageio.get_writer(out / 'videos' / 'route_gt_vs_render.mp4', fps=p['video_fps'], quality=7, macro_block_size=2)
        for i in range(0, n, step_v):
            raw, _, _ = render(splats, viewmats[i], Kv, wv, hv, p['sh_degree'], bg, aa=p['antialiased'])
            im = (raw.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            g = cv2.resize(gt[i].cpu().numpy(), (wv, hv), interpolation=cv2.INTER_AREA)
            frame = np.concatenate([g, im], 1)
            cv2.putText(frame, f'GT  frame {i}{" (held out)" if test[i] else ""}', (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            cv2.putText(frame, 'Gaussian splatting render', (wv + 10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            wr.append_data(frame)
        wr.close()
        # novel view: 3 m up, 1.5 m to the left, pitched 20 deg down (camera axes: x right, y down, z forward)
        th = math.radians(20)
        Rp = torch.tensor([[1, 0, 0], [0, math.cos(th), -math.sin(th)], [0, math.sin(th), math.cos(th)]], dtype=torch.float32, device=dev)
        wr = imageio.get_writer(out / 'videos' / 'novel_view_raised.mp4', fps=p['video_fps'], quality=7, macro_block_size=2)
        c2w_t = torch.tensor(c2w, dtype=torch.float32, device=dev)
        for i in range(0, n, step_v):
            m = c2w_t[i].clone()
            m[:3, 3] = m[:3, 3] + m[:3, :3] @ torch.tensor([-1.5, -3.0, 0.0], device=dev)
            m[:3, :3] = m[:3, :3] @ Rp.T
            raw, _, _ = render(splats, torch.linalg.inv(m), Kv, wv, hv, p['sh_degree'], bg, aa=p['antialiased'])
            wr.append_data((raw.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
        wr.close()
        # novel view 2: one lane to the left (1.5 m), same height and pitch -- a realistic lane change
        wr = imageio.get_writer(out / 'videos' / 'novel_view_lane_left.mp4', fps=p['video_fps'], quality=7, macro_block_size=2)
        for i in range(0, n, step_v):
            m = c2w_t[i].clone()
            m[:3, 3] = m[:3, 3] + m[:3, :3] @ torch.tensor([-1.5, 0.0, 0.0], device=dev)
            raw, _, _ = render(splats, torch.linalg.inv(m), Kv, wv, hv, p['sh_degree'], bg, aa=p['antialiased'])
            wr.append_data((raw.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
        wr.close()
        # depth of a few held-out frames
        for i in test_ids[:: max(1, len(test_ids) // 4)][:4]:
            rd, _, _ = render(splats, viewmats[i], Kt, w, h, p['sh_degree'], bg, mode='RGB+ED', aa=p['antialiased'])
            dep = rd[..., 3].cpu().numpy()
            dn = (np.clip(dep / 40.0, 0, 1) * 255).astype(np.uint8)
            dc = cv2.applyColorMap(255 - dn, cv2.COLORMAP_TURBO)
            rgb = (rd[..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)[..., ::-1]
            cv2.imwrite(str(out / 'renders' / f'depth_{i:05d}.jpg'), np.concatenate([rgb, dc], 1), [cv2.IMWRITE_JPEG_QUALITY, 90])
    timings['render'] = time.time() - t0
    timings['total'] = time.time() - t_all

    # 7. bookkeeping
    if not a.render_only:
        ti = json.load(open(out / 'test_info.json'))
        ti.update(status='success', experiment=f'{a.experiment}_track{a.track}' + (f'_seg{a.segment}' if a.segment is not None else '')
                  + (f'_block{a.block}' if a.block is not None else ''),
                  version='gsplat_scene-6',
                  seed=p['seed'], frame_count=n,
                  parameters=dict(params=p, track=cfg, pose_scale_to_metres=scale, calibration=cal, calibration_key=cal_key,
                                  n_train=int(len(train_ids)), n_test=int(len(test_ids)), image_size=[w, h],
                                  init_points=n_init, loger_points_before_voxel=n_raw,
                                  mask_pixels=int(mask_np.sum()), hood_pixels=int(hood.sum())),
                  input_sha256={'poses': digest(resolve(cfg['poses'])), 'metric_ref': digest(resolve(cfg['metric_ref'])),
                                'calib': digest(resolve(cfg['calib']))},
                  inputs_manifest=inputs_manifest,
                  timings_seconds=timings,
                  summary=dict(test_metrics=metrics, n_gaussians=int(len(splats['means'])),
                               gsplat_version=__import__('gsplat').__version__, torch=torch.__version__),
                  command=' '.join(sys.argv),
                  note='Scene reconstruction only (not a submission). Poses fixed to the best run; held-out frames never trained on.')
        (out / 'test_info.json').write_text(json.dumps(ti, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('run:', out, json.dumps(timings), flush=True)


if __name__ == '__main__':
    main()
