#!/usr/bin/env python3
"""Why are Dev TRACK objects missed? Join every missed in-scope GT frame to the tracker trace (analysis only; GT is
read for evaluation and never feeds predictions).

Each missed GT frame (no same-class output within 2 m) gets one reason, from the nearest same-class live track
(ego-frame distance < 2 m) in the trace written by scripts/t1_trace.py:
  no_track   no live track within 2 m (sub-split by the nearest raw measurement: meas<2 / meas<4 / far / none)
  range      track exists but is beyond the class output range (max_out_range[_car])
  inactive   track exists, in range, not yet active (activity test not passed)
  gated      track active but not output (rider / flow / road / hits gates)
Writes <out>/fn_release.csv (per missed frame) and fn_release_objects.csv (per GT object), prints a summary.

  python scripts/t2/fn_release.py <run> <trace_dir> <out_dir> [--max-out-car 45 --max-out 55]
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS, iter_frames  # noqa: E402
from mot.geometry import transform  # noqa: E402

DEV = DATASETS['02'] / 'development'
sys.path.insert(0, str(DEV))
import metric  # noqa: E402  (official, read-only; in_scope only)


def xyz(r, keys=('x', 'y', 'z')):
    return np.array([float(r[k]) for k in keys])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('trace')
    ap.add_argument('out')
    ap.add_argument('--max-out-car', type=float, default=45.)
    ap.add_argument('--max-out', type=float, default=55.)
    a = ap.parse_args()
    run, tdir, out = Path(a.run), Path(a.trace), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    poses, ts = {}, {}
    for fr in iter_frames(DATASETS['02'], 'development'):
        poses[fr.id], ts[fr.id] = fr.T_ref_ego, fr.timestamp_ns * 1e-9
    gt = {r['Id']: json.loads(r['Target']) for r in csv.DictReader(open(DEV / 'development_solution.csv'))}
    outs, trace, meas = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in csv.DictReader(open(run / 'dev_submission_tracks.csv')):
        outs[r['Id']].append(r)
    for r in csv.DictReader(open(tdir / 'trace.csv')):
        if r['dup'] == '0':
            trace[r['Id']].append(r)
    for r in csv.DictReader(open(tdir / 'meas.csv')):
        meas[r['Id']].append(r)

    # GT world positions -> world speed per object (central difference over +-2 frames; evaluation only)
    fids = sorted(gt)
    wpos = defaultdict(dict)
    for f in fids:
        for o in gt[f]['targets'] + gt[f]['ignore']:
            wpos[str(o['id'])][f] = transform(poses[f], np.array(o['xyz'], float))[0]

    def gt_speed(gid, f):
        fs = sorted(wpos[gid])
        k = fs.index(f)
        f0, f1 = fs[max(k - 2, 0)], fs[min(k + 2, len(fs) - 1)]
        dt = ts[f1] - ts[f0]
        return float(np.linalg.norm(wpos[gid][f1][:2] - wpos[gid][f0][:2]) / dt) if dt > 0 else float('nan')

    rows = []
    for f in fids:
        cal = gt[f]['calibration']
        for o in gt[f]['targets']:
            if not metric.in_scope(o['xyz'], cal):
                continue
            p = np.array(o['xyz'], float)
            hit = any(r['cls'] == o['cls'] and np.linalg.norm(xyz(r) - p) < 2 for r in outs.get(f, []))
            rng = float(np.hypot(p[0], p[1]))
            row = dict(Id=f, frame=int(f.split('_')[-1]), gid=str(o['id']), cls=o['cls'], gx=p[0], gy=p[1], gz=p[2],
                       rng=rng, v_gt=gt_speed(str(o['id']), f), hit=int(hit), reason='hit', sub='', uid='',
                       hits='', active='', act_by='', t_rng='', sig_v='', v_trk='', rider_n='', meas_n='', d_trk='')
            if not hit:
                cand = [(np.linalg.norm(xyz(r, ('ex', 'ey', 'ez')) - p), r) for r in trace.get(f, []) if r['cls'] == o['cls']]
                cand = [c for c in cand if c[0] < 2]
                dm = min([np.linalg.norm(xyz(r) - p) for r in meas.get(f, []) if r['cls'] == o['cls']], default=99.)
                if not cand:
                    row['reason'] = 'no_track'
                    row['sub'] = 'meas<2' if dm < 2 else 'meas<4' if dm < 4 else 'meas_far' if dm < 99 else 'no_meas'
                else:
                    d, r = min(cand, key=lambda c: c[0])
                    lim = a.max_out_car if o['cls'] == 'Car' else a.max_out
                    tr_rng = float(r['rng'])
                    reason = ('range' if tr_rng > lim else 'inactive' if r['active'] != '1' else 'gated')
                    row.update(reason=reason, uid=r['uid'], hits=r['hits'], active=r['active'], act_by=r['act_by'],
                               t_rng=tr_rng, sig_v=r['sig_v'], v_trk=float(np.hypot(float(r['vx']), float(r['vy']))),
                               rider_n=r['rider_n'], meas_n=r['meas_n'], d_trk=float(d))
            rows.append(row)

    keys = list(rows[0])
    with open(out / 'fn_release.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)

    miss = [r for r in rows if not r['hit']]
    print('in-scope TRACK frames %d, hit %d, missed %d' % (len(rows), len(rows) - len(miss), len(miss)))
    print('missed by class x reason:', sorted(Counter((r['cls'], r['reason']) for r in miss).items()))
    print('no_track sub-split      :', sorted(Counter((r['cls'], r['sub']) for r in miss if r['reason'] == 'no_track').items()))

    per = defaultdict(list)
    for r in rows:
        per[r['gid']].append(r)
    obj = []
    for gid, rs in per.items():
        rs.sort(key=lambda r: r['frame'])
        c = Counter(r['reason'] for r in rs)
        first_hit = next((r['frame'] for r in rs if r['hit']), None)
        obj.append(dict(gid=gid, cls=rs[0]['cls'], n=len(rs), hit=c['hit'], range=c['range'], inactive=c['inactive'],
                        gated=c['gated'], no_track=c['no_track'], f0=rs[0]['frame'], f1=rs[-1]['frame'],
                        first_hit=first_hit if first_hit is not None else '', r0=round(rs[0]['rng'], 1),
                        r_min=round(min(r['rng'] for r in rs), 1),
                        v_med=round(float(np.nanmedian([r['v_gt'] for r in rs])), 2),
                        uids=','.join(sorted({r['uid'] for r in rs if r['uid']}))))
    obj.sort(key=lambda o: -(o['n'] - o['hit']))
    with open(out / 'fn_release_objects.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(obj[0]))
        w.writeheader()
        w.writerows(obj)
    print('\n gid     cls      n  hit range inact gated notrk  f0-f1     first_hit  r0   r_min v_med  uids')
    for o in obj:
        if o['n'] == o['hit']:
            continue
        print(' %-7s %-7s %3d %4d %5d %5d %5d %5d  %3d-%3d  %5s  %5.1f %5.1f %5.2f  %s' % (
            o['gid'], o['cls'], o['n'], o['hit'], o['range'], o['inactive'], o['gated'], o['no_track'], o['f0'], o['f1'],
            o['first_hit'], o['r0'], o['r_min'], o['v_med'], o['uids']))


if __name__ == '__main__':
    main()
