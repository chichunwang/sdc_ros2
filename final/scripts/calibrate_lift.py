#!/usr/bin/env python3
"""Calibrate the depth-cue constants of mot/lift.py on the Development set (M02 GT).

Pairs merged detections with GT centres (per-frame Hungarian on projected position), drops pairs
whose cues all disagree with the GT depth (occluded GT behind the detected vehicle), then fits
kappa, H, (h_ground, off), (s_net, b_net) and each cue's relative error model a + b*z.
Prints a ready-to-paste ClassGeom per class. Development GT is used for calibration only.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mot.dataset import DATASETS, iter_frames  # noqa: E402
from mot.detect import load_cache  # noqa: E402
from mot import lift as L  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def project(calib, p):
    import cv2
    pc = calib.T_cam_ego[:3, :3] @ p + calib.T_cam_ego[:3, 3]
    uv, _ = cv2.projectPoints(pc[None], np.zeros(3), np.zeros(3), calib.K, calib.D)
    return uv[0, 0], pc[2]


def capture_time_targets(ds):
    """GT centres moved to the image capture time (calibration only; --capture-time).

    The image of frame k is captured at camera_timestamp_ns, `lag` = frame ts - camera ts earlier than the GT (frame
    time, released pose). Same causal pose model as the pipeline's timing meas='camfr': released poses are the ego at
    the frame time, moved to the capture time with the last twist. Object world velocity: central difference of the GT
    track (Dev GT, fitting only). Returns {frame id: {gt id: xyz in the ego frame at the capture time}}."""
    from mot.egopose import PoseExtrapolator
    frames = list(iter_frames(ds, 'development'))
    gt = {r['Id']: json.loads(r['Target']) for r in csv.DictReader(open(ds / 'development/development_solution.csv'))}
    tracks = {}
    for fr in frames:
        for o in gt[fr.id]['targets'] + gt[fr.id]['ignore']:
            Xw = fr.T_ref_ego[:3, :3] @ np.array(o['xyz'], float) + fr.T_ref_ego[:3, 3]
            tracks.setdefault(str(o['id']), []).append((fr.timestamp_ns * 1e-9, fr.id, Xw))
    vel = {}
    for gid, obs in tracks.items():
        for i, (t, fid, X) in enumerate(obs):
            a, b = obs[max(i - 1, 0)], obs[min(i + 1, len(obs) - 1)]
            vel[(gid, fid)] = (b[2] - a[2]) / (b[0] - a[0]) if b[0] - a[0] > 1e-3 else np.zeros(3)
    ext, last_T, out = PoseExtrapolator(), None, {}
    for fr in frames:
        if last_T is None or not np.array_equal(fr.T_ref_ego, last_T):
            ext.push(fr.timestamp_ns * 1e-9, fr.T_ref_ego)
            last_T = fr.T_ref_ego
        Tc = ext.at(fr.camera_timestamp_ns * 1e-9)
        lag = (fr.timestamp_ns - fr.camera_timestamp_ns) * 1e-9
        Ti = np.linalg.inv(Tc)
        d = {}
        for o in gt[fr.id]['targets'] + gt[fr.id]['ignore']:
            gid = str(o['id'])
            Xw = fr.T_ref_ego[:3, :3] @ np.array(o['xyz'], float) + fr.T_ref_ego[:3, 3]
            Xc = Xw - vel[(gid, fr.id)] * lag
            d[gid] = Ti[:3, :3] @ Xc + Ti[:3, 3]
        out[fr.id] = d
    return out


def collect(det_tag, depth_tag, capture_time=False):
    ds = DATASETS['02']
    cap = capture_time_targets(ds) if capture_time else None
    _, dets = load_cache(ROOT / 'outputs/cache/det' / det_tag / 'M02.json')
    dz = np.load(ROOT / 'outputs/cache/depth' / depth_tag / 'M02.npz') if depth_tag else None
    dmap = dict(zip(dz['ids'], dz['depth'])) if dz is not None else {}
    gt = {r['Id']: json.loads(r['Target']) for r in csv.DictReader(open(ds / 'development/development_solution.csv'))}
    p = L.LiftParams()
    rows = []
    for fr in iter_frames(ds, 'development'):
        c = fr.calib
        objs = L.merge_classes(dets[fr.id], p)
        G = [(o, 'T') for o in gt[fr.id]['targets']] + [(o, 'I') for o in gt[fr.id]['ignore']]
        if not objs or not G:
            continue
        cost = np.full((len(G), len(objs)), 1e3)
        proj = []
        for i, (o, _) in enumerate(G):
            xyz = cap[fr.id][str(o['id'])] if cap is not None else np.array(o['xyz'])
            uv, zc = project(c, xyz)
            proj.append((uv, zc))
            for j, (cls, s, box, _, _r) in enumerate(objs):
                if cls != o['cls']:
                    continue
                x1, y1, x2, y2 = box
                w, h = x2 - x1, y2 - y1
                if x1 - 0.1 * w <= uv[0] <= x2 + 0.1 * w and y1 - 0.1 * h <= uv[1] <= y2 + 0.1 * h:
                    cost[i, j] = abs(uv[0] - (x1 + x2) / 2) / w + abs(uv[1] - (y1 + y2) / 2) / h
        ri, ci = linear_sum_assignment(cost)
        for i, j in zip(ri, ci):
            if cost[i, j] >= 1e3:
                continue
            o, kind = G[i]
            cls, s, box, cc, _r = objs[j]
            x1, y1, x2, y2 = box
            uv, zc = proj[i]
            nb, nt = L._undistort(c, [[(x1 + x2) / 2, y2], [(x1 + x2) / 2, y1]])
            net_d = L.sample_depth(dmap.get(fr.id), box)
            rows.append(dict(fid=fr.id, kind=kind, cls=cls, score=s, x1=x1, y1=y1, x2=x2, y2=y2, u=uv[0], v=uv[1],
                             zc=zc, hn=nb[1] - nt[1], nbx=nb[0], nby=nb[1], net=net_d, coco=cc,
                             gx=o['xyz'][0], gy=o['xyz'][1], gz=o['xyz'][2]))
    return rows, c


def ground_depth(c, nbx, nby, hg, off):
    R, t = c.T_cam_ego[:3, :3], c.T_cam_ego[:3, 3]
    C = -R.T @ t
    ray = np.c_[nbx, nby, np.ones_like(nbx)] @ R
    tt = (-hg - C[2]) / ray[:, 2]
    P = C + tt[:, None] * ray
    hor = ray.copy()
    hor[:, 2] = 0
    hor /= np.linalg.norm(hor, axis=1, keepdims=True)
    Pc = (P + off * hor) @ R.T + t
    z = Pc[:, 2]
    z[(ray[:, 2] >= -1e-4) | (tt <= 0)] = np.nan
    return z


def sig_fit(z, rel):
    """relative abs error ~ a + b z  (MAD-based per range bin, then least squares)."""
    bins = [0, 10, 20, 30, 40, 80]
    zs, ss = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (z >= lo) & (z < hi) & np.isfinite(rel)
        if m.sum() >= 8:
            zs.append(np.median(z[m]))
            ss.append(1.4826 * np.median(np.abs(rel[m])))
    # piecewise-linear table (z knots, relative std), floored at 2 %
    return (tuple(round(float(v), 1) for v in zs), tuple(round(float(max(v, 0.02)), 3) for v in ss)), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--det', default='yolo11x_1440')
    ap.add_argument('--depth', default='dav2L_518')
    ap.add_argument('--capture-time', action='store_true',
                    help='fit against the GT centres moved to the image capture time (pipeline timing meas=camfr)')
    a = ap.parse_args()
    rows, c = collect(a.det, a.depth, a.capture_time)
    import pandas as pd
    df = pd.DataFrame(rows)
    df['kfrac'] = (df.v - df.y1) / (df.y2 - df.y1)
    out = {}
    for cls in ['Car', 'Scooter']:
        d = df[(df.cls == cls) & (df.kind == 'T')].copy()
        bottom_ok = d.y2 < c.height - 3
        # rough cues with current defaults to reject occlusion pairs
        g0 = L.LiftParams().geom[cls]
        zh = g0.H / d.hn
        zn = g0.s_net * d.net
        zg = ground_depth(c, d.nbx.values, d.nby.values, g0.h_ground, g0.off)
        med = np.nanmedian(np.c_[zh, zn, zg], axis=1)
        inl = (np.abs(med - d.zc) / d.zc < 0.3).values
        d = d[inl]
        bo = (d.y2 < c.height - 3).values
        kappa = float(np.median(d.kfrac))
        H = float(np.median((d.zc * d.hn)[bo]))
        best = None
        for hg in np.arange(1.4, 2.2, 0.01):
            for off in np.arange(0.0, 3.5, 0.05):
                z = ground_depth(c, d.nbx.values[bo], d.nby.values[bo], hg, off)
                e = np.nanmedian(np.abs(np.log(z / d.zc.values[bo])))
                if best is None or e < best[0]:
                    best = (e, hg, off)
        _, hg, off = best
        m = np.isfinite(d.net.values)
        # robust linear fit zc = s*net + b (iteratively reweighted, Huber-like)
        X = np.c_[d.net.values[m], np.ones(m.sum())]
        y = d.zc.values[m]
        w = np.ones(len(y))
        for _ in range(20):
            sw = np.sqrt(w)
            s_net, b_net = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
            r = np.abs(y - X @ [s_net, b_net])
            w = 1.0 / np.maximum(r, 0.5)
        zg = ground_depth(c, d.nbx.values, d.nby.values, hg, off)
        zh = H / d.hn.values
        zn = s_net * d.net.values + b_net
        z = d.zc.values
        sg, tg = sig_fit(z[bo], np.log(zg[bo] / z[bo]))
        sh, th = sig_fit(z[bo], np.log(zh[bo] / z[bo]))
        sn, tn = sig_fit(z, np.log(zn / z))
        geom = L.ClassGeom(round(kappa, 3), round(float(hg), 3), round(float(off), 3), round(H, 3),
                           round(float(s_net), 4), round(float(b_net), 3), sg, sh, sn)
        out[cls] = geom
        print('%s: pairs %d, inliers %d (%.0f%%)' % (cls, len(inl), inl.sum(), 100 * inl.mean()))
        print('  ', geom)
    (ROOT / 'outputs/cache/explore').mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / 'outputs/cache/explore' / ('calib_pairs_%s_%s%s.csv' % (a.det, a.depth, '_cap' if a.capture_time else '')),
              index=False)


if __name__ == '__main__':
    main()
