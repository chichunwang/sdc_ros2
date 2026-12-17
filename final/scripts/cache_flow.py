#!/usr/bin/env python3
"""Per-detection optical-flow motion features (Track02, moving ego), cached per sequence.

Per frame t, using only frame t and the previous distinct image (strictly online):
1. RAFT-large dense flow t -> previous image (torchvision, weights Raft_Large_Weights.C_T_SKHT_V2);
2. camera motion from the static background: pixels outside every detection box (score >= 0.1, 4 px margin), below
   the upper 38 % of the image and above the hood, raw DAv2 depth < 60 -> 3D points of camera t, flow end points in the
   previous image -> PnP-RANSAC (1 px). A global depth scale error cancels: the same raw depth is used for objects;
3. for every merged Car / Scooter box of frame t (mot.lift.merge_classes, default LiftParams) the static hypothesis
   (box pixels at the box's median raw depth, moved with the camera motion) is compared with the observed flow:
     r_par  : median residual (px) along the epipolar / parallax direction (radial motion or depth error),
     r_perp : median residual (px) perpendicular to it (lateral motion; independent of depth),
     plx    : parallax of the static prediction (px), i.e. how informative r_par is (r_par / plx = relative radial
              motion: 0 static, about -1 moving with the ego, > 0 oncoming).
     z_raw  : the raw DAv2 depth used for the static prediction (the parallax scales as 1 / depth, so the tracker can
              re-evaluate r_par / plx at a better depth estimate: plx' = plx z_raw / z', r_par' = r_par + plx - plx').
Output: outputs/cache/flow/<tag>/<SEQ>.json  {frame id: {'dt': s, 'inl': n, 'boxes': [[x1,y1,x2,y2,r_par,r_perp,plx,z_raw], ...]}}

  python scripts/cache_flow.py [--seqs M01,M02,M03,M04] [--tag raft_l]
  python scripts/cache_flow.py --tag raft_l_truck08 --truck 0.8 --base raft_l

--truck K merges with LiftParams(truck_as_car=K) so the COCO truck boxes that the lift turns into Car (pipeline
variant truck=K) also get flow features. With --base TAG every frame and every box already in that cache is copied
unchanged (same dt, inl and features; frames missing there stay missing), and only the boxes new to this merge are
computed, so the cache differs from the base by added rows only (RAFT / PnP on the GPU are not bit-reproducible).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS, iter_frames  # noqa: E402
from mot.detect import cache_path, load_cache  # noqa: E402
from mot.lift import LiftParams, merge_classes  # noqa: E402

DEV = 'cuda'


def to_t(im):
    t = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()[None] / 255.0
    return (t * 2 - 1).to(DEV)


def box_features(F, D, calib, rvec, tvec, box):
    H, W = D.shape
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    r0, r1 = int(y1 + 0.3 * h), int(y2 - 0.1 * h) + 1
    c0, c1 = int(x1 + 0.25 * w), int(x2 - 0.25 * w) + 1
    yy, xx = np.mgrid[max(r0, 0):min(r1, H):2, max(c0, 0):min(c1, W):2]
    yy, xx = yy.ravel(), xx.ravel()
    if len(yy) < 4:
        return None
    P = np.stack([xx, yy], 1).astype(np.float64)
    n = cv2.undistortPoints(P.reshape(-1, 1, 2), calib.K, calib.D)[:, 0]
    Z = float(np.median(D[yy, xx]))

    def proj(z, t):
        p, _ = cv2.projectPoints(np.c_[n * z, np.full(len(n), z)], rvec, t, calib.K, calib.D)
        return p[:, 0]
    pred = proj(Z, tvec)
    res = np.median(P + F[yy, xx] - pred, 0)
    par = np.median(proj(0.5 * Z, tvec) - pred, 0)
    pn = float(np.linalg.norm(par))
    u = par / pn if pn > 1e-6 else np.array([1.0, 0.0])
    plx = float(np.linalg.norm(np.median(pred - proj(1e6, tvec * 0), 0)))
    return [float(res @ u), float(res[0] * -u[1] + res[1] * u[0]), plx, Z]


def estimate_flow(model, fr, im, prev, depth, raw, lp, old=None, new=None):
    """Estimate t -> previous distinct image, without accessing other frames."""
    calib = fr.calib
    H, W = im.shape[:2]
    with torch.no_grad():
        F = model(to_t(im), to_t(prev[0]), num_flow_updates=20)[-1][0].permute(1, 2, 0).cpu().numpy()
    # RAFT otherwise holds a multi-GB correlation pyramid during the next depth estimate.
    model.corr_block.corr_pyramid.clear()
    dt = max((fr.camera_timestamp_ns - prev[1]) * 1e-9, 1e-3)
    D = cv2.resize(depth.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    mask = np.ones((H, W), bool)
    for x1, y1, x2, y2, s, k in raw:
        if s >= 0.1:
            mask[max(int(y1) - 4, 0):int(y2) + 4, max(int(x1) - 4, 0):int(x2) + 4] = False
    mask[:int(0.38 * H)] = False
    mask[int(0.93 * H):] = False
    mask &= D < 60
    ys, xs = np.nonzero(mask[::8, ::8])
    ys, xs = ys * 8, xs * 8
    sel = np.random.default_rng(0).permutation(len(ys))[:3000]
    ys, xs = ys[sel], xs[sel]
    if len(ys) < 50:
        return old
    pts = np.stack([xs, ys], 1).astype(np.float64)
    nrm = cv2.undistortPoints(pts.reshape(-1, 1, 2), calib.K, calib.D)[:, 0]
    X = np.c_[nrm * D[ys, xs, None], D[ys, xs]]
    ok, rvec, tvec, inl = cv2.solvePnPRansac(X, pts + F[ys, xs], calib.K, calib.D, reprojectionError=1.0,
                                             iterationsCount=200, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or inl is None or len(inl) < 50:
        return old
    boxes = [] if old is None else list(old['boxes'])
    todo = [b for _, _, b, _, _ in merge_classes(raw, lp, calib.width)] if old is None else new
    for box in todo:
        f = box_features(F, D, calib, rvec, tvec, box)
        if f is not None:
            boxes.append([round(float(v), 2) for v in box] + [round(v, 4) for v in f])
    return (dict(dt=round(dt, 5), inl=int(len(inl)), boxes=boxes) if old is None
                  else dict(dt=old['dt'], inl=old['inl'], boxes=boxes, added=len(boxes) - len(old['boxes'])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seqs', default='M01,M02,M03,M04')
    ap.add_argument('--tag', default='raft_l')
    ap.add_argument('--det-tag', default='yolo11x_1440')
    ap.add_argument('--depth-tag', default='dav2L_518')
    ap.add_argument('--truck', type=float, default=0.0, help='LiftParams.truck_as_car of the merge (variant truck=K)')
    ap.add_argument('--base', default='', help='copy frames / boxes of this cache tag unchanged, add only new boxes')
    a = ap.parse_args()
    weights = Raft_Large_Weights.C_T_SKHT_V2
    model = raft_large(weights=weights).eval().to(DEV)
    wpath = Path(torch.hub.get_dir()) / 'checkpoints' / Path(weights.url).name
    wsha = hashlib.sha256(wpath.read_bytes()).hexdigest() if wpath.exists() else None
    out_dir = ROOT / 'outputs/cache/flow' / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    lp = LiftParams()
    lp.truck_as_car = a.truck
    for seq in a.seqs.split(','):
        base = None
        if a.base:
            base = json.loads((ROOT / 'outputs/cache/flow' / a.base / ('%s.json' % seq)).read_text())['frames']
        ds = DATASETS['02'] if seq.startswith('M') else DATASETS['01']
        role = 'development' if seq == 'M02' else 'test'
        dets = load_cache(cache_path(ROOT / 'outputs/cache', a.det_tag, seq))[1]
        z = np.load(ROOT / 'outputs/cache/depth' / a.depth_tag / ('%s.npz' % seq))
        depth = dict(zip(z['ids'], z['depth']))
        res, prev, t0 = {}, None, time.time()
        for fr in iter_frames(ds, role, only_seq=[seq]):
            im = cv2.imread(str(fr.image_path))
            if prev is None or fr.duplicate:
                if prev is None:
                    prev = (im, fr.camera_timestamp_ns)
                continue
            calib = fr.calib
            H, W = im.shape[:2]
            if base is not None:
                old = base.get(fr.id)
                if old is None:          # base had no camera motion here: keep the frame missing
                    prev = (im, fr.camera_timestamp_ns)
                    continue
                known = {tuple(b[:4]) for b in old['boxes']}
                new = [box for _, _, box, _, _ in merge_classes(dets[fr.id], lp, calib.width)
                       if tuple(round(float(v), 2) for v in box) not in known]
                if not new:
                    res[fr.id] = old
                    prev = (im, fr.camera_timestamp_ns)
                    continue
            packet = estimate_flow(model, fr, im, prev, depth[fr.id], dets[fr.id], lp,
                                   old if base is not None else None, new if base is not None else None)
            prev = (im, fr.camera_timestamp_ns)
            if packet is not None:
                res[fr.id] = packet
        meta = dict(model='torchvision raft_large', weights=str(weights), weights_url=weights.url, weights_sha256=wsha,
                    det_tag=a.det_tag, depth_tag=a.depth_tag, frames=len(res), truck_as_car=a.truck, base=a.base or None)
        (out_dir / ('%s.json' % seq)).write_text(json.dumps(dict(meta=meta, frames=res)))
        print(seq, 'frames', len(res), '%.1f s' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
