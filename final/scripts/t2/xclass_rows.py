#!/usr/bin/env python3
"""Output rows whose track was updated this frame by a detection of the other class (analysis only; replays the
online pipeline unchanged). Dev rows are labelled T (same class within 2 m of a TRACK) or none.

  python scripts/t2/xclass_rows.py '<variant>'
"""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
from mot import tracker as T
from mot.dataset import DATASETS
from mot.pipeline import run_sequence, variant
from run_track import load_inputs
HOLD = {}
orig = T.OnlineTracker.step
def step(self, *a, **k):
    HOLD['trk'] = self
    return orig(self, *a, **k)
T.OnlineTracker.step = step
cfg = variant(sys.argv[1])
ds = DATASETS['02']
gt = {r['Id']: json.loads(r['Target']) for r in csv.DictReader(open(ds / 'development/development_solution.csv'))}
tot = Counter(); per = defaultdict(Counter)
for seq in ['M02', 'M01', 'M03', 'M04']:
    role = 'development' if seq == 'M02' else 'test'
    meta, dets, depth, pro = load_inputs(cfg, seq)
    T.Track._count = 0
    for fr, meas, out, _ in run_sequence(ds, role, seq, cfg, dets, depth, pro):
        trk = HOLD['trk']
        outs = {o[0]: o for o in out}
        for tr in trk.tracks:
            if tr.out_id is None or tr.out_id not in outs or tr.tsu != 0 or tr.box is None:
                continue
            dc = [m.cls for m in meas if max(abs(a - b) for a, b in zip(m.box, tr.box)) < 0.6]
            if not dc:
                continue
            x = dc[0] != tr.out_cls
            tot[(seq, x)] += 1
            if x:
                lab = '-'
                if role == 'development':
                    p = np.array(outs[tr.out_id][2:5]); o = gt[fr.id]
                    dT = min([np.linalg.norm(p - np.array(t['xyz'])) for t in o['targets'] if t['cls'] == tr.out_cls], default=99)
                    lab = 'T' if dT < 2 else 'none'
                per[(seq, tr.out_id, tr.out_cls)][lab] += 1
for seq in ['M02', 'M01', 'M03', 'M04']:
    print(seq, 'output rows updated by same-class det %d, by other-class det %d' % (tot[(seq, False)], tot[(seq, True)]))
for k, v in sorted(per.items(), key=lambda kv: -sum(kv[1].values()))[:25]:
    print(k, dict(v))
