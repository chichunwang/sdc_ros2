#!/usr/bin/env python3
"""Audit of a run's output tracks in the world frame (analysis only, never feeds back into predictions).

For every output track (sequence, track id) of a submission's tracks.csv: lifetime, class, output range, world
path length, net world displacement, Theil-Sen world speed of the whole output segment and of its first 10 frames.
A parked vehicle output by mistake shows a small net displacement over many frames (or a hook: large path, small
net). On Dev each track is also labelled with the share of its frames within 2 m of a same-class TRACK / IGNORE GT.

  python scripts/t2/audit_tracks.py outputs/run/<run> [--tag submission_2|dev_submission]
Writes <run>/analysis/t2_audit_<tag>.csv and t2_audit_<tag>_<seq>.png (BEV, suspicious tracks highlighted).
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS, iter_frames  # noqa: E402
from mot.geometry import transform  # noqa: E402


def theil_sen_speed(t, P):
    if len(t) < 3:
        return np.nan
    i, j = np.triu_indices(len(t), 1)
    dt = t[j] - t[i]
    ok = dt > 0.05
    if ok.sum() < 3:
        return np.nan
    v = np.median((P[j] - P[i])[ok] / dt[ok, None], axis=0)
    return float(np.hypot(*v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--tag', default='submission_2')
    ap.add_argument('--min-frames', type=int, default=5)
    a = ap.parse_args()
    run = Path(a.run)
    role = 'development' if a.tag == 'dev_submission' else 'test'
    ds = DATASETS['02'] if a.tag != 'submission_1' else DATASETS['01']
    poses, ts = {}, {}
    for fr in iter_frames(ds, role):
        poses[fr.id] = fr.T_ref_ego
        ts[fr.id] = fr.timestamp_ns * 1e-9
    gt = {}
    if role == 'development':
        for r in csv.DictReader(open(DATASETS['02'] / 'development/development_solution.csv')):
            g = json.loads(r['Target'])
            gt[r['Id']] = g
    tracks = defaultdict(list)
    for r in csv.DictReader(open(run / ('%s_tracks.csv' % a.tag))):
        p = np.array([float(r['x']), float(r['y']), float(r['z'])])
        tracks[(r['sequence'], r['track_id'])].append((r['Id'], r['cls'], p))
    rows = []
    for (seq, tid), obs in tracks.items():
        t = np.array([ts[o[0]] for o in obs])
        W = np.array([transform(poses[o[0]], o[2])[0] for o in obs])
        rng = np.array([np.hypot(o[2][0], o[2][1]) for o in obs])
        steps = np.linalg.norm(np.diff(W[:, :2], axis=0), axis=1) if len(W) > 1 else np.zeros(0)
        net = float(np.linalg.norm(W[-1, :2] - W[0, :2]))
        row = dict(seq=seq, track_id=tid, cls=obs[0][1], n=len(obs), f0=obs[0][0], f1=obs[-1][0],
                   dur_s=round(float(t[-1] - t[0]), 2), r_first=round(float(rng[0]), 1),
                   r_med=round(float(np.median(rng)), 1), path_m=round(float(steps.sum()), 1), net_m=round(net, 1),
                   v_ts=round(theil_sen_speed(t, W[:, :2]), 2), v_ts10=round(theil_sen_speed(t[:10], W[:10, :2]), 2))
        if gt:
            k = defaultdict(int)
            for fid, cls, p in obs:
                g = gt[fid]
                dT = min([np.linalg.norm(p - np.array(o['xyz'])) for o in g['targets'] if o['cls'] == cls], default=99)
                dI = min([np.linalg.norm(p - np.array(o['xyz'])) for o in g['ignore'] if o['cls'] == cls], default=99)
                k['T' if dT < 2 else 'I' if dI < 2 else 'loc' if min(dT, dI) < 4 else 'none'] += 1
            row.update(gt_T=k['T'], gt_I=k['I'], gt_loc=k['loc'], gt_none=k['none'])
        # parked-like: little net motion for its lifetime, or mostly back-and-forth (hook / slide)
        row['susp'] = int(row['n'] >= a.min_frames and (row['v_ts'] < 1.0 or (net < 0.35 * row['path_m'] and row['path_m'] > 5)))
        rows.append(row)
    rows.sort(key=lambda r: (r['seq'], -r['n']))
    out = run / 'analysis'
    out.mkdir(exist_ok=True)
    with open(out / ('t2_audit_%s.csv' % a.tag), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for seq in sorted({r['seq'] for r in rows}):
        fig, ax = plt.subplots(figsize=(11, 9))
        ego = np.array([poses[i][:2, 3] for i in poses if i.startswith(seq + '_')])
        ax.plot(ego[:, 0], ego[:, 1], 'k-', lw=2, label='ego')
        for r in rows:
            if r['seq'] != seq:
                continue
            obs = tracks[(seq, r['track_id'])]
            W = np.array([transform(poses[o[0]], o[2])[0] for o in obs])
            col = 'red' if r['susp'] else ('tab:blue' if r['cls'] == 'Car' else 'tab:orange')
            ax.plot(W[:, 0], W[:, 1], '-', color=col, lw=1.6 if r['susp'] else 0.8, alpha=0.9)
            ax.text(W[0, 0], W[0, 1], '#%s' % r['track_id'], fontsize=7, color=col)
        ax.set_aspect('equal')
        ax.set_title('%s %s: output tracks in world frame (red = parked-like: v_TS < 1 m/s or hook)' % (run.name, seq))
        ax.grid(alpha=0.3)
        fig.savefig(out / ('t2_audit_%s_%s.png' % (a.tag, seq)), dpi=110, bbox_inches='tight')
        plt.close(fig)
    n_rows = sum(r['n'] for r in rows)
    n_susp = sum(r['n'] for r in rows if r['susp'])
    print('%d tracks, %d output rows; parked-like %d tracks / %d rows' % (
        len(rows), n_rows, sum(r['susp'] for r in rows), n_susp))
    for r in rows:
        if r['susp']:
            print({k: r[k] for k in r if k not in ('f0', 'f1')})


if __name__ == '__main__':
    main()
