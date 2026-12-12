#!/usr/bin/env python3
"""Confirmed tracks that are never (or only late) output, i.e. candidate misses (analysis only; replays the online
pipeline unchanged, GT is read only to label Dev rows).

For every track with >= --min-hits measured frames inside --max-range: class, life, range span, measured frames
before its first output (all of them if it is never output), the Theil-Sen world speed of its measured KF positions
inside the range (non-causal, analysis only), the mean rider / road shares and the mean flow rho. On Dev each
measured frame is labelled T / I / none (same-class GT TRACK / IGNORE within 2 m).

  python scripts/t2/inactive_tracks.py --variant '<variant>' [--seqs M02 M01 M03 M04] [--max-range 45] [--csv out.csv]
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import mot.tracker as T  # noqa: E402
from mot.dataset import DATASETS  # noqa: E402
from mot.geometry import inv_T, transform  # noqa: E402
from mot.pipeline import run_sequence, variant  # noqa: E402
from run_track import load_inputs  # noqa: E402

HOLD = {}


def theil_sen(t, P):
    if len(t) < 3:
        return float('nan')
    sl = []
    for i in range(len(t)):
        for j in range(i + 1, len(t)):
            if t[j] - t[i] >= 0.3:
                sl.append((P[j] - P[i]) / (t[j] - t[i]))
    if not sl:
        return float('nan')
    return float(np.hypot(*np.median(np.array(sl), axis=0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True)
    ap.add_argument('--seqs', nargs='+', default=['M02', 'M01', 'M03', 'M04'])
    ap.add_argument('--max-range', type=float, default=45.0)
    ap.add_argument('--min-hits', type=int, default=6)
    ap.add_argument('--csv', default=None)
    ap.add_argument('--dump', default=None, help='write every measured confirmed-track row (track_id = uid) to this '
                    'tracks.csv-style file, e.g. for scripts/t2/track_montage.py')
    a = ap.parse_args()
    dump = []
    cfg = variant(a.variant)
    orig = T.OnlineTracker.step

    def step(self, *args, **kw):
        HOLD['trk'] = self
        return orig(self, *args, **kw)
    T.OnlineTracker.step = step
    ds = DATASETS['02']
    gt = {r['Id']: json.loads(r['Target']) for r in csv.DictReader(open(ds / 'development/development_solution.csv'))}

    rows = []
    for seq in a.seqs:
        role = 'development' if seq == 'M02' else 'test'
        meta, dets, depth, pro = load_inputs(cfg, seq)
        T.Track._count = 0
        life = defaultdict(list)    # uid -> [(t, frame, world xy, range, cls, out?, label, rider, road, rho)]
        for fr, meas, out, _ in run_sequence(ds, role, seq, cfg, dets, depth, pro):
            trk = HOLD['trk']
            Tew = inv_T(fr.T_ref_ego)
            out_ids = {o[0] for o in out}
            t = fr.timestamp_ns * 1e-9
            for tr in trk.tracks:
                if tr.tsu != 0:
                    continue
                pe = transform(Tew, tr.x[:3])[0]
                r = float(np.hypot(pe[0], pe[1]))
                lab = '-'
                if role == 'development':
                    o = gt[fr.id]
                    dT = min([np.linalg.norm(pe - np.array(g['xyz'])) for g in o['targets'] if g['cls'] == tr.cls],
                             default=99)
                    dI = min([np.linalg.norm(pe - np.array(g['xyz'])) for g in o['ignore'] if g['cls'] == tr.cls],
                             default=99)
                    lab = 'T' if dT < 2 else 'I' if dI < 2 else 'none'
                rho = tr.flow_hist[-1][0] if tr.flow_hist else float("nan")
                rider = float(np.mean(tr.rider_hist)) if tr.rider_hist else float("nan")
                road = float(np.mean(tr.road_hist)) if tr.road_hist else float("nan")
                dump.append(dict(Id=fr.id, sequence=seq, track_id=tr.uid, cls=tr.cls, x='%.3f' % pe[0],
                                 y='%.3f' % pe[1], z='%.3f' % pe[2]))
                life[tr.uid].append((t, fr.index, tr.x[:2].copy(), r, tr.cls,
                                     tr.out_id is not None and tr.out_id in out_ids, lab, rider, road, rho))
        for uid, L in life.items():
            In = [q for q in L if q[3] <= a.max_range]
            if len(In) < a.min_hits:
                continue
            first_out = next((i for i, q in enumerate(In) if q[5]), None)
            pre = In if first_out is None else In[:first_out]
            tt = np.array([q[0] for q in In])
            P = np.array([q[2] for q in In])
            cls = max(set(q[4] for q in In), key=[q[4] for q in In].count)
            rows.append(dict(
                seq=seq, uid=uid, cls=cls, n_in=len(In), f0=In[0][1], f1=In[-1][1],
                r_max=max(q[3] for q in In), r_min=min(q[3] for q in In),
                n_out=sum(q[5] for q in In), n_pre=len(pre),
                f_out=In[first_out][1] if first_out is not None else -1,
                v_ts=theil_sen(tt, P),
                nT_pre=sum(q[6] == 'T' for q in pre), nI_pre=sum(q[6] == 'I' for q in pre),
                nT=sum(q[6] == 'T' for q in In), nN=sum(q[6] == 'none' for q in In),
                rider=float(np.nanmean([q[7] for q in In])) if In else float('nan'),
                road=float(np.nanmean([q[8] for q in In])) if In else float('nan'),
                rho=float(np.nanmedian([q[9] for q in In])) if In else float('nan')))
    keys = ['seq', 'uid', 'cls', 'n_in', 'f0', 'f1', 'r_max', 'r_min', 'n_out', 'n_pre', 'f_out', 'v_ts', 'nT_pre',
            'nI_pre', 'nT', 'nN', 'rider', 'road', 'rho']
    print(' '.join('%6s' % k[:6] for k in keys))
    for e in sorted(rows, key=lambda e: (e['seq'], -e['n_pre'])):
        if e['n_pre'] == 0:
            continue
        print(' '.join(('%6.1f' % e[k]) if isinstance(e[k], float) else '%6s' % str(e[k])[:6] for k in keys))
    if a.csv:
        with open(a.csv, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    if a.dump:
        with open(a.dump, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=['Id', 'sequence', 'track_id', 'cls', 'x', 'y', 'z'])
            w.writeheader()
            w.writerows(dump)


if __name__ == '__main__':
    main()
