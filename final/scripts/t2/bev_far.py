#!/usr/bin/env python3
"""Dev M02 bird's-eye analysis of far-range depth and speed errors (analysis only; GT is read for evaluation).

Question: do far vehicles get a compressed depth (measured range grows slower than true range), so that the
tracker sees only part of their radial (approach / recede) speed?

Inputs: a run with dev_submission_tracks.csv and a t1_trace.py trace directory (trace.csv, meas.csv) of the same
variant. Outputs in <out>:
  40_bev_dev.png/pdf     world BEV of GT TRACK paths vs output paths, and ego-frame error vectors GT -> output
  41_depth_vs_range.png  camera-depth ratio (cue / GT) vs GT range for each depth cue and for the tracker output
  42_speed_radial.png    tracker radial speed vs GT radial speed (world, along line of sight), by range
  far_pairs.csv          matched (frame, GT, output/trace) rows used in the plots
  far_summary.json       binned numbers shown in the figures

  python scripts/t2/bev_far.py <run> <trace_dir> <out_dir>
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS, iter_frames, load_calib  # noqa: E402
from mot.geometry import transform  # noqa: E402

DEV = DATASETS['02'] / 'development'
sys.path.insert(0, str(DEV))
import metric  # noqa: E402  (official, read-only; in_scope only)

BINS = np.arange(0, 60, 5)
CUES = [('z_ground', 'ground', '#1f77b4'), ('z_height', 'height', '#ff7f0e'), ('z_net', 'network', '#2ca02c'),
        ('zc', 'fused measurement', '#000000')]


def f(r, k):
    try:
        return float(r[k])
    except (TypeError, ValueError):
        return float('nan')


def match(P, G, gate):
    if not len(P) or not len(G):
        return []
    D = np.linalg.norm(P[:, None, :2] - G[None, :, :2], axis=2)
    r, c = linear_sum_assignment(np.where(D < gate, D, 1e6))
    return [(i, j) for i, j in zip(r, c) if D[i, j] < gate]


def binned(x, y, bins=BINS, q=(25, 50, 75), nmin=5):
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = y[(x >= lo) & (x < hi)]
        s = s[np.isfinite(s)]
        if len(s) >= nmin:
            out.append((0.5 * (lo + hi), *np.percentile(s, q), len(s)))
    return np.array(out).reshape(-1, len(q) + 2)


def main(run, tdir, out):
    run, tdir, out = Path(run), Path(tdir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cal = load_calib(DATASETS['02'], 'M02')
    Tce = cal.T_cam_ego
    poses, ts = {}, {}
    for fr in iter_frames(DATASETS['02'], 'development'):
        poses[fr.id], ts[fr.id] = fr.T_ref_ego, fr.timestamp_ns * 1e-9
    gt = {r['Id']: json.loads(r['Target']) for r in csv.DictReader(open(DEV / 'development_solution.csv'))}
    fids = sorted(gt)

    # GT world positions and velocities (central difference over +-2 frames, evaluation only)
    wpos = defaultdict(dict)
    for fid in fids:
        for o in gt[fid]['targets']:
            wpos[o['id']][fid] = transform(poses[fid], np.array(o['xyz'], float))[0]

    def gt_vel(gid, fid):
        fs = sorted(wpos[gid])
        k = fs.index(fid)
        a, b = fs[max(k - 2, 0)], fs[min(k + 2, len(fs) - 1)]
        dt = ts[b] - ts[a]
        return (wpos[gid][b][:2] - wpos[gid][a][:2]) / dt if dt > 0 else np.full(2, np.nan)

    trace, meas, outs = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in csv.DictReader(open(tdir / 'trace.csv')):
        if r['dup'] == '0':
            trace[r['Id']].append(r)
    for r in csv.DictReader(open(tdir / 'meas.csv')):
        meas[r['Id']].append(r)
    for r in csv.DictReader(open(run / 'dev_submission_tracks.csv')):
        outs[r['Id']].append(r)

    pairs, mrows = [], []
    for fid in fids:
        c = gt[fid]['calibration']
        T = [o for o in gt[fid]['targets'] if metric.in_scope(o['xyz'], c)]
        egow = poses[fid][:2, 3]
        for cls in ('Car', 'Scooter'):
            G = [o for o in T if o['cls'] == cls]
            Gx = np.array([o['xyz'] for o in G], float).reshape(-1, 3)
            # tracker state rows that were output this frame
            P = [r for r in trace.get(fid, []) if r['cls'] == cls and r['output'] == '1']
            Px = np.array([[f(r, 'ex'), f(r, 'ey'), f(r, 'ez')] for r in P], float).reshape(-1, 3)
            for i, j in match(Px, Gx, 4.0):
                g, r = G[j], P[i]
                gw = wpos[g['id']][fid]
                los = gw[:2] - egow
                u = los / max(np.linalg.norm(los), 1e-6)
                vg = gt_vel(g['id'], fid)
                vp = np.array([f(r, 'vx'), f(r, 'vy')])
                e = Px[i, :2] - Gx[j, :2]
                ue = Gx[j, :2] / max(np.linalg.norm(Gx[j, :2]), 1e-6)
                pairs.append(dict(Id=fid, frame=int(fid.split('_')[-1]), gid=g['id'], cls=cls, uid=r['uid'],
                                  out_id=r['out_id'], gx=Gx[j, 0], gy=Gx[j, 1], px=Px[i, 0], py=Px[i, 1],
                                  rng=float(np.hypot(*Gx[j, :2])), e_ray=float(e @ ue),
                                  e_lat=float(ue[0] * e[1] - ue[1] * e[0]),
                                  vg_r=float(vg @ u), vp_r=float(vp @ u),
                                  vg_t=float(u[0] * vg[1] - u[1] * vg[0]), vp_t=float(u[0] * vp[1] - u[1] * vp[0]),
                                  vg=float(np.linalg.norm(vg)), vp=float(np.linalg.norm(vp))))
            M = [r for r in meas.get(fid, []) if r['cls'] == cls]
            Mx = np.array([[f(r, 'x'), f(r, 'y'), f(r, 'z')] for r in M], float).reshape(-1, 3)
            for i, j in match(Mx, Gx, 4.0):
                zg = float((Tce[:3, :3] @ Gx[j] + Tce[:3, 3])[2])
                row = dict(Id=fid, gid=G[j]['id'], cls=cls, rng=float(np.hypot(*Gx[j, :2])), zgt=zg,
                           score=f(M[i], 'score'))
                for k, _, _ in CUES:
                    row[k] = f(M[i], k)
                mrows.append(row)

    with open(out / 'far_pairs.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(pairs[0]))
        w.writeheader()
        w.writerows(pairs)
    summary = {}

    # ---- 40: BEV ----
    fig, ax = plt.subplots(1, 2, figsize=(16, 7.5))
    eg = np.array([poses[k][:2, 3] for k in fids])
    ax[0].plot(eg[:, 0], eg[:, 1], '-', color='0.5', lw=3, alpha=.5, label='ego path')
    for gid, d in wpos.items():
        ks = sorted(d)
        xy = np.array([d[k][:2] for k in ks])
        ax[0].plot(xy[:, 0], xy[:, 1], '-', color='k', lw=.8, alpha=.6)
        ax[0].text(xy[-1, 0], xy[-1, 1], gid, fontsize=6, color='k')
    byid = defaultdict(list)
    for fid in fids:
        for r in outs.get(fid, []):
            p = transform(poses[fid], np.array([float(r['x']), float(r['y']), float(r['z'])]))[0]
            byid[(r['cls'], r['track_id'])].append(p[:2])
    for (cls, tid), xy in byid.items():
        xy = np.array(xy)
        ax[0].plot(xy[:, 0], xy[:, 1], '.', ms=2.5, color='tab:red' if cls == 'Car' else 'tab:blue')
    ax[0].plot([], [], '.', color='tab:red', label='output Car')
    ax[0].plot([], [], '.', color='tab:blue', label='output Scooter')
    ax[0].plot([], [], '-', color='k', label='GT TRACK (world)')
    ax[0].set_aspect('equal')
    ax[0].set_title('M02 world frame: GT TRACK paths vs T2-22 outputs')
    ax[0].legend(loc='best', fontsize=8)
    ax[0].set_xlabel('world x [m]')
    ax[0].set_ylabel('world y [m]')
    P = np.array([[p['gx'], p['gy'], p['px'], p['py'], p['e_ray']] for p in pairs])
    sc = ax[1].quiver(P[:, 1], P[:, 0], P[:, 3] - P[:, 1], P[:, 2] - P[:, 0], P[:, 4], cmap='coolwarm',
                      clim=(-4, 4), angles='xy', scale_units='xy', scale=1, width=.0025)
    for rr in (10, 20, 30, 40, 50):
        t = np.linspace(-np.pi / 2, np.pi / 2, 100)
        ax[1].plot(rr * np.sin(t), rr * np.cos(t), ':', color='0.7', lw=.8)
        ax[1].text(0, rr, '%d m' % rr, fontsize=7, color='0.5')
    ax[1].set_xlim(25, -25)
    ax[1].set_ylim(0, 58)
    ax[1].set_aspect('equal')
    ax[1].set_xlabel('ego y (left +) [m]')
    ax[1].set_ylabel('ego x (forward) [m]')
    ax[1].set_title('ego frame: arrow GT -> output, colour = along-ray error (+ too far)')
    plt.colorbar(sc, ax=ax[1], label='along-ray error [m]')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / ('40_bev_dev.' + ext), dpi=140)
    plt.close(fig)

    # ---- 41: depth ratio vs range ----
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    for cls, a in zip(('Car', 'Scooter'), ax):
        R = [m for m in mrows if m['cls'] == cls]
        rng = np.array([m['rng'] for m in R])
        summary[cls] = {}
        for k, name, col in CUES:
            ratio = np.array([m[k] / m['zgt'] for m in R])
            b = binned(rng, ratio)
            if len(b):
                a.plot(b[:, 0], b[:, 2], 'o-', color=col, label=name, lw=2 if k == 'zc' else 1.2)
                a.fill_between(b[:, 0], b[:, 1], b[:, 3], color=col, alpha=.1)
                summary[cls][name] = b.round(3).tolist()
        Q = [p for p in pairs if p['cls'] == cls]
        rr = np.array([p['rng'] for p in Q])
        ratio = np.array([(p['rng'] + p['e_ray']) / p['rng'] for p in Q])
        b = binned(rr, ratio)
        if len(b):
            a.plot(b[:, 0], b[:, 2], 's--', color='tab:purple', lw=2, label='tracker output (range ratio)')
            summary[cls]['output'] = b.round(3).tolist()
        a.axhline(1, color='0.5', lw=.8)
        a.set_ylim(.7, 1.3)
        a.set_xlabel('GT range [m]')
        a.set_ylabel('measured / GT camera depth (median, IQR band)')
        a.set_title('%s: depth ratio by cue (<1 = too near)' % cls)
        a.legend(fontsize=8)
        a.grid(alpha=.3)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / ('41_depth_vs_range.' + ext), dpi=140)
    plt.close(fig)

    # ---- 42: radial speed ----
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
    for cls, a in zip(('Car', 'Scooter'), ax[:2]):
        Q = [p for p in pairs if p['cls'] == cls and p['vg'] > 1.0]
        if not Q:
            continue
        x = np.array([p['vg_r'] for p in Q])
        y = np.array([p['vp_r'] for p in Q])
        r = np.array([p['rng'] for p in Q])
        s = a.scatter(x, y, c=r, s=8, cmap='viridis', vmin=0, vmax=55)
        lim = max(np.nanmax(np.abs(x)), np.nanmax(np.abs(y)), 1) * 1.05
        a.plot([-lim, lim], [-lim, lim], 'k-', lw=.8)
        a.plot([-lim, lim], [-lim / 2, lim / 2], ':', color='0.5', lw=.8, label='half speed')
        a.set_xlim(-lim, lim)
        a.set_ylim(-lim, lim)
        a.set_aspect('equal')
        a.set_xlabel('GT radial speed [m/s] (+ receding, world)')
        a.set_ylabel('tracker radial speed [m/s]')
        a.set_title('%s (GT speed > 1 m/s), colour = range' % cls)
        a.legend(fontsize=8)
        plt.colorbar(s, ax=a, label='GT range [m]')
    a = ax[2]
    summary['radial_gain'] = {}
    for cls, col in (('Car', 'tab:red'), ('Scooter', 'tab:blue')):
        Q = [p for p in pairs if p['cls'] == cls and abs(p['vg_r']) > 2.0]
        r = np.array([p['rng'] for p in Q])
        g = np.array([p['vp_r'] / p['vg_r'] for p in Q])
        b = binned(r, g, bins=np.arange(0, 60, 10))
        if len(b):
            a.errorbar(b[:, 0], b[:, 2], yerr=[b[:, 2] - b[:, 1], b[:, 3] - b[:, 2]], fmt='o-', color=col,
                       capsize=3, label=cls)
            for x0, _, m, _, n in b:
                a.text(x0, m + .05, 'n=%d' % n, fontsize=7, color=col)
            summary['radial_gain'][cls] = b.round(3).tolist()
    a.axhline(1, color='0.5', lw=.8)
    a.set_ylim(-.2, 1.6)
    a.set_xlabel('GT range [m]')
    a.set_ylabel('tracker / GT radial speed (median, IQR)')
    a.set_title('radial speed gain (|GT radial| > 2 m/s)')
    a.legend()
    a.grid(alpha=.3)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / ('42_speed_radial.' + ext), dpi=140)
    plt.close(fig)
    json.dump(summary, open(out / 'far_summary.json', 'w'), indent=1)
    print(json.dumps(summary['radial_gain']))
    for cls in ('Car', 'Scooter'):
        print(cls, {k: [(x[0], x[2], int(x[4])) for x in v] for k, v in summary[cls].items()})


if __name__ == '__main__':
    main(*sys.argv[1:4])
