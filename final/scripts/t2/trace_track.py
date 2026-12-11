#!/usr/bin/env python3
"""Frame-by-frame internal state of chosen output tracks (analysis only; replays the online pipeline unchanged).

Per frame of the track's life: hits, active / act_by, range, KF speed and its chi2, the latest optical-flow sample
(rho = relative radial motion, lateral m/s), the flow summary used by the tracker, the mean road share and rider share.

  python scripts/t2/trace_track.py --variant '<variant>' --seq M04 --ids 13 24 [--role test]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from mot import tracker as T  # noqa: E402
from mot.dataset import DATASETS  # noqa: E402
from mot.geometry import inv_T, transform  # noqa: E402
from mot.pipeline import run_sequence, variant  # noqa: E402
from run_track import load_inputs  # noqa: E402

HOLD = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True)
    ap.add_argument('--seq', required=True)
    ap.add_argument('--ids', nargs='+', required=True, help='output track ids')
    ap.add_argument('--role', default=None)
    ap.add_argument('--run', default=None, help='run dir whose detections.csv gives the cues of the associated box')
    a = ap.parse_args()
    role = a.role or ('development' if a.seq == 'M02' else 'test')
    cfg = variant(a.variant)
    orig = T.OnlineTracker.step

    def step(self, *args, **kw):
        HOLD['trk'] = self
        return orig(self, *args, **kw)
    T.OnlineTracker.step = step
    meta, dets, depth, pro = load_inputs(cfg, a.seq)

    import csv
    run_det = {}
    if a.run:
        tag = 'dev_submission' if role == 'development' else 'submission_2'
        for r in csv.DictReader(open(Path(a.run) / ('%s_detections.csv' % tag))):
            run_det.setdefault(r['Id'], []).append(r)

    def cue_str(fid, box):
        if box is None or fid not in run_det:
            return '-'
        for r in run_det[fid]:
            if max(abs(float(r[k]) - b) for k, b in zip(('x1', 'y1', 'x2', 'y2'), box)) < 0.6:
                return 'g%.1f h%.1f n%.1f -> %.1f s%.2f' % (float(r['z_ground']), float(r['z_height']), float(r['z_net']),
                                                          float(r['zc']), float(r['score']))
        return '?'

    def replay(want):
        T.Track._count = 0
        uids, rows = {}, []
        for fr, meas, out, _ in run_sequence(DATASETS['02'], role, a.seq, cfg, dets, depth, pro):
            trk = HOLD['trk']
            Tew = inv_T(fr.T_ref_ego)
            for tr in trk.tracks:
                if tr.out_id in a.ids:
                    uids[tr.uid] = tr.out_id
                if tr.uid not in want:
                    continue
                pe = transform(Tew, tr.x[:3])[0]
                v = tr.x[3:5]
                m2 = float(v @ np.linalg.solve(tr.P[3:5, 3:5], v))
                fl = trk._flow_motion(tr) if cfg.tracker.flow_mode != 'off' else None
                last = tr.flow_hist[-1] if tr.flow_hist else None
                rows.append('%s #%s uid%d h%2d tsu%d act=%-10s r=%5.1f |v|=%5.2f chi2=%7.1f flow_last=%s flow_sum=%s '
                            'road=%.2f rider=%d/%d out=%d' % (
                                fr.id, want[tr.uid], tr.uid, tr.hits, tr.tsu, (tr.act_by or '-') if tr.active else '-',
                                np.hypot(pe[0], pe[1]), np.hypot(*v), m2,
                                'None' if last is None else '(%s, %.2f)' % (
                                    'nan' if not np.isfinite(last[0]) else '%+.2f' % last[0], last[1]),
                                'None' if fl is None else '(%.2f, %s)' % (fl[0], 'None' if fl[1] is None else '%.2f' % fl[1]),
                                float(np.mean(tr.road_hist)) if tr.road_hist else -1, tr.rider_n, tr.meas_n,
                                int(any(o[0] == tr.out_id for o in out))) + (
                                ' box=%s' % ('-' if tr.box is None else ','.join('%.0f' % v for v in tr.box))
                                + ' cues=%s' % cue_str(fr.id, tr.box)))
        return uids, rows

    uids, _ = replay({})
    _, rows = replay(uids)
    print('\n'.join(rows))


if __name__ == '__main__':
    main()
