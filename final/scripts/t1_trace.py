#!/usr/bin/env python3
"""Diagnostics only: run the online pipeline and dump the tracker's internal state per frame and track.

  python scripts/t1_trace.py --track 01 --role test --variant <variant> --out outputs/cache/t1/<name>

Writes <out>/trace.csv (one row per frame x live track) and <out>/meas.csv (lifted measurements).
The pipeline itself is unchanged (same generator, same config); this script only reads the tracker object
after each step, so the predictions are identical to scripts/run_track.py. Nothing here feeds back into
the predictions; hindsight summaries built from these files are for analysis only.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from mot.dataset import DATASETS, sequences  # noqa: E402
from mot.geometry import inv_T, transform  # noqa: E402
from mot import tracker as trk_mod  # noqa: E402
from mot.pipeline import run_sequence, variant  # noqa: E402
from run_track import load_inputs  # noqa: E402

FIELDS = ['Id', 'seq', 'frame', 'dup', 'uid', 'out_id', 'cls', 'hits', 'tsu', 'meas_n', 'rider_n', 'active', 'act_by',
          'img_state', 'moved_img', 'output', 'wx', 'wy', 'wz', 'vx', 'vy', 'sig_v', 'ex', 'ey', 'ez', 'rng',
          'x1', 'y1', 'x2', 'y2', 'road', 'px1', 'py1', 'px2', 'py2']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--track', default='01')
    ap.add_argument('--role', default='test')
    ap.add_argument('--variant', default='default')
    ap.add_argument('--seqs', default='')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    cfg = variant(a.variant)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    holder = {}
    orig_init = trk_mod.OnlineTracker.__init__

    def init(self, *args, **kw):          # remember the tracker created for the current sequence
        orig_init(self, *args, **kw)
        holder['t'] = self
    trk_mod.OnlineTracker.__init__ = init
    import mot.pipeline as pl
    pl.OnlineTracker = trk_mod.OnlineTracker
    ft = open(out / 'trace.csv', 'w', newline='')
    fm = open(out / 'meas.csv', 'w', newline='')
    wt, wm = csv.writer(ft), csv.writer(fm)
    wt.writerow(FIELDS)
    wm.writerow(['Id', 'seq', 'frame', 'cls', 'score', 'x1', 'y1', 'x2', 'y2', 'x', 'y', 'z', 'zc', 'z_ground',
                 'z_height', 'z_net', 'rel_sig', 'rider'])
    ds = DATASETS[a.track]
    seqs = [s for s in sequences(ds, a.role) if not a.seqs or s in a.seqs.split(',')]
    for seq in seqs:
        meta, dets, depth, depth_pro = load_inputs(cfg, seq)
        for fr, meas, outs, _ in run_sequence(ds, a.role, seq, cfg, dets, depth, depth_pro):
            tr_ = holder['t']
            T_ego_world = inv_T(fr.T_ref_ego)
            out_ids = {o[0] for o in outs}
            for m in meas:
                wm.writerow([fr.id, seq, fr.index, m.cls, '%.3f' % m.score, *['%.1f' % v for v in m.box],
                             *['%.3f' % v for v in m.xyz], '%.3f' % m.zc,
                             *['%.3f' % m.cues.get(k, np.nan) for k in ('ground', 'height', 'net')],
                             '%.4f' % m.rel_sig, int(m.rider)])
            for t in tr_.tracks:
                pe = transform(T_ego_world, t.x[:3])[0]
                b = t.box if t.box is not None else (np.nan,) * 4
                wt.writerow([fr.id, seq, fr.index, int(fr.duplicate), t.uid, t.out_id or '', t.cls, t.hits, t.tsu,
                             t.meas_n, t.rider_n, int(bool(t.active)), t.act_by or '', t.img_state or '',
                             int(bool(t.moved_img)), int(t.out_id in out_ids and t.out_id is not None),
                             *['%.3f' % v for v in t.x[:3]], '%.3f' % t.x[3], '%.3f' % t.x[4],
                             '%.3f' % float(np.sqrt(np.trace(t.P[3:5, 3:5]))),
                             *['%.3f' % v for v in pe], '%.2f' % float(np.hypot(pe[0], pe[1])),
                             *['%.1f' % v for v in b], '%.2f' % (float(np.mean(t.road_hist)) if t.road_hist else np.nan),
                             *['%.1f' % v for v in (getattr(t, 'pred_box', None) or (np.nan,) * 4)]])
        print(seq, 'done')
    ft.close()
    fm.close()
    print('wrote', out)


if __name__ == '__main__':
    main()
