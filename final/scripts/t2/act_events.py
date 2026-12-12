#!/usr/bin/env python3
"""Activation events of one variant (analysis only; replays the online pipeline unchanged).

For every track that becomes active: class, which cue activated it (act_by), range at birth / when it first entered
the activation range gate / at activation, how many frames it had been inside the gate before it activated, the KF
speed and its chi2 at activation, and its output rows. On Dev (M02) the output rows are labelled against the GT
(T = same class within 2 m of a TRACK, I = of an IGNORE, none); on Test the world displacement of the output rows
(net m over the output duration) is given instead.

  python scripts/t2/act_events.py --variant '<variant>' [--seqs M02 M01 M03 M04] [--csv out.csv]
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
from mot import tracker as T  # noqa: E402
from mot.dataset import DATASETS  # noqa: E402
from mot.geometry import inv_T, transform  # noqa: E402
from mot.pipeline import run_sequence, variant  # noqa: E402
from run_track import load_inputs  # noqa: E402

HOLD = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True)
    ap.add_argument('--seqs', nargs='+', default=['M02', 'M01', 'M03', 'M04'])
    ap.add_argument('--csv', default=None)
    a = ap.parse_args()
    cfg = variant(a.variant)
    c = cfg.tracker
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
        ev, gate0, was_active = {}, {}, set()
        outs = defaultdict(list)        # uid -> [(frame index, world xyz, label)]
        for fr, meas, out, _ in run_sequence(ds, role, seq, cfg, dets, depth, pro):
            trk = HOLD['trk']
            Tew = inv_T(fr.T_ref_ego)
            by_out = {}
            for tr in trk.tracks:
                pe = transform(Tew, tr.x[:3])[0]
                r = float(np.hypot(pe[0], pe[1]))
                if tr.uid not in ev and tr.uid not in was_active:
                    ev.setdefault(('birth', tr.uid), (fr.index, r))
                amr = c.act_max_range_car if (c.act_max_range_car > 0 and tr.cls == 'Car') else c.act_max_range
                if tr.uid not in gate0 and (amr <= 0 or r <= amr) and tr.hits >= c.min_hits:
                    gate0[tr.uid] = (fr.index, r)
                if tr.active and tr.uid not in was_active:
                    was_active.add(tr.uid)
                    v = tr.x[3:5]
                    m2 = float(v @ np.linalg.solve(tr.P[3:5, 3:5], v))
                    g = gate0.get(tr.uid, (fr.index, r))
                    ev[tr.uid] = dict(seq=seq, uid=tr.uid, cls=tr.cls, act_by=tr.act_by, f_act=fr.index, r_act=r,
                                      r_birth=ev[('birth', tr.uid)][1], f_birth=ev[('birth', tr.uid)][0],
                                      r_gate=g[1], in_gate=fr.index - g[0], v=float(np.hypot(*v)), chi2=m2,
                                      hits=tr.hits)
                    fl = trk._flow_motion(tr) if c.flow_mode != 'off' else None
                    rh = [s_[0] for s_ in tr.flow_hist[-c.flow_n:] if np.isfinite(s_[0])]
                    ev[tr.uid].update(fl_lat=fl[0] if fl else np.nan,
                                      fl_rad=fl[1] if fl and fl[1] is not None else np.nan,
                                      rho=float(np.median(rh)) if rh else np.nan, n_fl=len(tr.flow_hist[-c.flow_n:]))
                if tr.out_id is not None:
                    by_out[tr.out_id] = tr.uid
            for oid, cls, x, y, z in out:
                uid = by_out.get(oid)
                if uid is None:
                    continue
                p = np.array([x, y, z])
                lab = '-'
                if role == 'development':
                    o = gt[fr.id]
                    dT = min([np.linalg.norm(p - np.array(t['xyz'])) for t in o['targets'] if t['cls'] == cls], default=99)
                    dI = min([np.linalg.norm(p - np.array(t['xyz'])) for t in o['ignore'] if t['cls'] == cls], default=99)
                    lab = 'T' if dT < 2 else 'I' if dI < 2 else 'none'
                pw = transform(fr.T_ref_ego, p)[0]
                outs[uid].append((fr.index, pw, lab, oid, cls))
        for uid, e in ev.items():
            if not isinstance(uid, int) or uid not in outs:
                continue
            o = outs[uid]
            f = [q[0] for q in o]
            P = np.array([q[1][:2] for q in o])
            dur = (max(f) - min(f)) * 0.1
            e.update(out_id=o[0][3], out_cls=o[0][4], n=len(o), nT=sum(q[2] == 'T' for q in o),
                     nI=sum(q[2] == 'I' for q in o), nN=sum(q[2] == 'none' for q in o),
                     net_m=float(np.linalg.norm(P[-1] - P[0])), v_net=float(np.linalg.norm(P[-1] - P[0]) / max(dur, 0.1)))
            rows.append(e)
    keys = ['seq', 'out_id', 'out_cls', 'act_by', 'n', 'nT', 'nI', 'nN', 'r_birth', 'r_gate', 'in_gate', 'r_act', 'v',
            'chi2', 'net_m', 'v_net', 'f_birth', 'f_act', 'hits', 'fl_lat', 'fl_rad', 'rho', 'n_fl']
    print(' '.join('%7s' % k[:7] for k in keys))
    for e in sorted(rows, key=lambda e: (e['seq'], int(e['out_id']))):
        print(' '.join(('%7.1f' % e[k]) if isinstance(e[k], float) else '%7s' % e[k] for k in keys))
    if a.csv:
        with open(a.csv, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
