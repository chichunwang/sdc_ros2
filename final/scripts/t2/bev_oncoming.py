#!/usr/bin/env python3
"""Ego-frame bird's-eye view of approaching (oncoming) tracks and their release delay (no GT used).

For every sequence of a role: all output rows of the trace drawn in the current ego frame, coloured by the tracker's
world radial speed (negative = approaching along the line of sight). For tracks whose median output radial speed is
< -3 m/s, the not-yet-output frames inside the car output range are drawn as black x (rows that could have been
released earlier). Writes <out>.png/pdf and <out>.json (per track: first frame inside range, first output, lost rows).

  python scripts/t2/bev_oncoming.py <trace_dir> <role> <out_stem> [--range-car 45]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('role')
    ap.add_argument('out')
    ap.add_argument('--range-car', type=float, default=45.)
    a = ap.parse_args()
    poses = {fr.id: fr.T_ref_ego for fr in iter_frames(DATASETS['02'], a.role)}
    tr = defaultdict(list)
    for r in csv.DictReader(open(Path(a.trace) / 'trace.csv')):
        if r['dup'] == '0':
            tr[(r['seq'], r['uid'])].append(r)

    def vr(r):
        w = np.array([float(r['wx']), float(r['wy'])])
        u = w - poses[r['Id']][:2, 3]
        u /= max(np.linalg.norm(u), 1e-6)
        return float(np.array([float(r['vx']), float(r['vy'])]) @ u)

    seqs = sorted({k[0] for k in tr})
    fig, axs = plt.subplots(1, len(seqs), figsize=(5.2 * len(seqs), 8.5), squeeze=False)
    info = []
    for ax, seq in zip(axs[0], seqs):
        pts, lost = [], []
        for (s, uid), v in tr.items():
            if s != seq:
                continue
            o = [r for r in v if r['output'] == '1']
            for r in o:
                pts.append((float(r['ey']), float(r['ex']), vr(r)))
            if len(o) < 3 or np.median([vr(r) for r in o]) > -3:
                continue
            i0 = v.index(o[0])
            lim = a.range_car if v[0]['cls'] == 'Car' else 55.
            pre = [r for r in v[:i0] if float(r['rng']) <= lim]
            for r in pre:
                lost.append((float(r['ey']), float(r['ex'])))
            if pre:
                info.append(dict(seq=seq, uid=uid, cls=v[0]['cls'], first_seen=int(v[0]['frame']),
                                 first_seen_rng=float(v[0]['rng']), in_range=int(pre[0]['frame']),
                                 first_out=int(o[0]['frame']), first_out_rng=float(o[0]['rng']), lost=len(pre),
                                 vr_out=float(np.median([vr(r) for r in o]))))
            mid = o[len(o) // 2]
            ax.text(float(mid['ey']), float(mid['ex']), '#' + uid, fontsize=6, clip_on=True)
        P = np.array(pts).reshape(-1, 3)
        sc = ax.scatter(P[:, 0], P[:, 1], c=P[:, 2], cmap='coolwarm_r', vmin=-12, vmax=12, s=4)
        if lost:
            L = np.array(lost)
            ax.plot(L[:, 0], L[:, 1], 'kx', ms=5, mew=1.2, label='approaching, not yet output (%d)' % len(L))
        for rr in (15, 30, a.range_car):
            t = np.linspace(-np.pi / 2, np.pi / 2, 100)
            ax.plot(rr * np.sin(t), rr * np.cos(t), ':', color='0.6', lw=.8)
        ax.set_xlim(25, -25)
        ax.set_ylim(0, 60)
        ax.set_aspect('equal')
        ax.set_title('%s %s: outputs coloured by world radial speed' % (a.role, seq), fontsize=9)
        ax.set_xlabel('ego y (left +) [m]')
        ax.set_ylabel('ego x (forward) [m]')
        ax.legend(loc='upper left', fontsize=7)
        ax.grid(alpha=.25)
    plt.colorbar(sc, ax=axs[0].tolist(), label='world radial speed [m/s] (red = approaching)', shrink=.7)
    out = Path(a.out)
    for ext in ('png', 'pdf'):
        fig.savefig(out.with_suffix('.' + ext), dpi=130, bbox_inches='tight')
    json.dump(info, open(out.with_suffix('.json'), 'w'), indent=1)
    print('lost rows', sum(i['lost'] for i in info), 'tracks', len(info))


if __name__ == '__main__':
    main()
