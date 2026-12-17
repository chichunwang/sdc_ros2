#!/usr/bin/env python3
"""Test-set audit of a Track02 run without any GT: list suspicious tracks for visual checking (analysis only).

Uses the tracker trace of the same variant (scripts/t1_trace.py --role test), the lifted measurements and the flow
cache. Motion is judged from MEASURED world positions inside a trusted range (default 30 m, where the depth cues agree
on Dev to a few percent), fitted with a straight line over time: v_near (m/s) and its spread. Categories:

  P  parked-output suspect   output >= 3 rows, >= 8 near measurements over >= 1 s, v_near < 0.7 m/s
  M  moving, never output    no output row, >= 5 near measurements over >= 0.5 s, v_near >= 2 m/s, and the flow also
                             sees motion (median |rho| >= 0.3 or median |lateral residual| >= 1.5 px): measured
                             positions alone jitter enough to fake 2-10 m/s on parked scooters (flow rho ~ 0)
  L  late release            output, v_near >= 2 m/s, >= 5 frames inside the output range before the first output
  F  fragment / ID switch    an output id ends and another output id of the same class starts within 3 frames,
                             within 3 m (world) of the predicted end position
  J  jump                    consecutive output rows of one id move > 3 m in world in one frame step

Writes <out>/audit.csv and <out>/60_audit_<SEQ>.png/pdf (world BEV: ego path, all output rows grey, suspects coloured
and labelled with the output id or #uid).

  python scripts/t2/test_audit.py <run> <trace_dir> <flow_tag> <out_dir>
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS, iter_frames  # noqa: E402
from mot.geometry import transform  # noqa: E402

NEAR = 30.0
COL = dict(P='tab:orange', M='tab:red', L='tab:blue', F='tab:purple', J='tab:brown')
NAME = dict(P='parked-output suspect', M='moving, never output', L='late release', F='fragment / ID switch',
            J='position jump > 3 m')


def fit_speed(t, xy):
    t = np.asarray(t) - t[0]
    A = np.c_[t, np.ones_like(t)]
    coef, *_ = np.linalg.lstsq(A, xy, rcond=None)
    res = xy - A @ coef
    return float(np.linalg.norm(coef[0])), float(np.sqrt((res ** 2).sum(1).mean()))


def main(run, tdir, flow_tag, out):
    run, tdir, out = Path(run), Path(tdir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    poses, ts = {}, {}
    for fr in iter_frames(DATASETS['02'], 'test'):
        poses[fr.id], ts[fr.id] = fr.T_ref_ego, fr.timestamp_ns * 1e-9
    meas = {}
    for r in csv.DictReader(open(tdir / 'meas.csv')):
        meas[(r['Id'], r['x1'], r['y2'])] = r
    flow = {}
    for seq in ('M01', 'M03', 'M04'):
        d = json.loads((ROOT / 'outputs/cache/flow' / flow_tag / ('%s.json' % seq)).read_text())['frames']
        for fid, v in d.items():
            flow[fid] = np.array(v['boxes'], float).reshape(len(v['boxes']), -1)
    tr = defaultdict(list)
    for r in csv.DictReader(open(tdir / 'trace.csv')):
        if r['dup'] == '0':
            tr[(r['seq'], r['uid'])].append(r)

    rows = []
    outs = defaultdict(list)          # (seq, out_id) -> [(frame, world xy, cls)]
    for (seq, uid), v in tr.items():
        cls = v[0]['cls']
        o = [r for r in v if r['output'] == '1']
        near_t, near_xy, rho, lat = [], [], [], []
        for r in v:
            if r['tsu'] != '0' or float(r['rng']) > NEAR:
                continue
            m = meas.get((r['Id'], r['x1'], r['y2']))
            if m is None:
                continue
            w = transform(poses[r['Id']], np.array([float(m['x']), float(m['y']), float(m['z'])]))[0]
            near_t.append(ts[r['Id']])
            near_xy.append(w[:2])
            F = flow.get(r['Id'])
            if F is not None and len(F):
                k = np.nonzero((np.abs(F[:, 0] - float(r['x1'])) < .1) & (np.abs(F[:, 3] - float(r['y2'])) < .1))[0]
                if len(k) and F[k[0], 6] > 3:
                    rho.append(F[k[0], 4] / F[k[0], 6])
                    lat.append(F[k[0], 5])
        v_near = sd = np.nan
        span = (near_t[-1] - near_t[0]) if near_t else 0.
        if len(near_t) >= 3 and span > 0:
            v_near, sd = fit_speed(np.array(near_t), np.array(near_xy))
        lim = 45. if cls == 'Car' else 55.
        pre = []
        if o:
            i0 = v.index(o[0])
            pre = [r for r in v[:i0] if float(r['rng']) <= lim]
        cat = []
        if len(o) >= 3 and len(near_t) >= 8 and span >= 1.0 and v_near < 0.7:
            cat.append('P')
        flow_moving = bool(rho) and (abs(float(np.median(rho))) >= 0.3 or abs(float(np.median(lat))) >= 1.5)
        if not o and len(near_t) >= 5 and span >= 0.5 and v_near >= 2.0 and flow_moving:
            cat.append('M')
        if o and v_near >= 2.0 and len(pre) >= 5:
            cat.append('L')
        for r in o:
            outs[(seq, r['out_id'])].append((int(r['frame']), np.array([float(r['wx']), float(r['wy'])]), cls,
                                             np.array([float(r['vx']), float(r['vy'])])))
        if cat:
            rows.append(dict(seq=seq, uid=uid, out_id=o[0]['out_id'] if o else '', cls=cls, cats=''.join(cat),
                             frames='%s-%s' % (v[0]['frame'], v[-1]['frame']),
                             out_frames='%s-%s' % (o[0]['frame'], o[-1]['frame']) if o else '', n_out=len(o),
                             n_near=len(near_t), span_s=round(span, 2), v_near=round(v_near, 2), fit_rms=round(sd, 2),
                             rho_med=round(float(np.median(rho)), 3) if rho else '',
                             lat_px=round(float(np.median(lat)), 2) if lat else '', pre_in_range=len(pre),
                             first_out_rng=round(float(o[0]['rng']), 1) if o else '',
                             min_rng=round(min(float(r['rng']) for r in v), 1),
                             wx=round(float(np.mean([float(r['wx']) for r in v])), 1),
                             wy=round(float(np.mean([float(r['wy']) for r in v])), 1)))
    # fragments and jumps on the output ids
    ends = defaultdict(list)
    for (seq, oid), L in outs.items():
        L.sort(key=lambda q: q[0])
        ends[seq].append((oid, L))
        for a, b in zip(L[:-1], L[1:]):
            if b[0] - a[0] == 1 and np.linalg.norm(b[1] - a[1]) > 3.0:
                rows.append(dict(seq=seq, uid='', out_id=oid, cls=a[2], cats='J', frames='%d-%d' % (a[0], b[0]),
                                 out_frames='', n_out=len(L), v_near='', wx=round(float(b[1][0]), 1),
                                 wy=round(float(b[1][1]), 1), note='jump %.1f m' % np.linalg.norm(b[1] - a[1])))
    for seq, E in ends.items():
        for oid, L in E:
            f1, p1, c1, v1 = L[-1]
            for oid2, L2 in E:
                if oid2 == oid:
                    continue
                f2, p2, c2, _ = L2[0]
                if c2 == c1 and 1 <= f2 - f1 <= 3:
                    pred = p1 + v1 * 0.1 * (f2 - f1)
                    d = float(np.linalg.norm(p2 - pred))
                    if d < 3.0:
                        rows.append(dict(seq=seq, uid='', out_id='%s->%s' % (oid, oid2), cls=c1, cats='F',
                                         frames='%d-%d' % (f1, f2), out_frames='', n_out='', v_near='',
                                         wx=round(float(p2[0]), 1), wy=round(float(p2[1]), 1),
                                         note='gap %d frames, %.1f m from prediction' % (f2 - f1, d)))
    keys = ['seq', 'cats', 'out_id', 'uid', 'cls', 'frames', 'out_frames', 'n_out', 'n_near', 'span_s', 'v_near',
            'fit_rms', 'rho_med', 'lat_px', 'pre_in_range', 'first_out_rng', 'min_rng', 'wx', 'wy', 'note']
    rows.sort(key=lambda r: (r['seq'], r['cats'], str(r['out_id'])))
    with open(out / 'audit.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in keys})

    for seq in ('M01', 'M03', 'M04'):
        ids = sorted(k for k in poses if k.startswith(seq))
        eg = np.array([poses[k][:2, 3] for k in ids])
        # split the drive into ~100 m pieces along the ego path so each BEV panel keeps an equal aspect
        cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(eg, axis=0), axis=1))]
        npan = max(1, int(np.ceil(cum[-1] / 100.)))
        fig, axs = plt.subplots(npan, 1, figsize=(14, 4.2 * npan), squeeze=False)
        for pi, ax in enumerate(axs[:, 0]):
            sel = (cum >= pi * 100. - 5) & (cum <= (pi + 1) * 100. + 5)
            E = eg[sel]
            ax.plot(eg[:, 0], eg[:, 1], '-', color='0.6', lw=5, alpha=.35, label='ego path' if pi == 0 else None)
            ax.plot(eg[0, 0], eg[0, 1], 'k>', ms=9)
            for (s_, oid), L in outs.items():
                if s_ != seq:
                    continue
                P = np.array([q[1] for q in L])
                ax.plot(P[:, 0], P[:, 1], '.', color='0.45' if L[0][2] == 'Car' else '0.75', ms=2.5)
            seen = set()
            for r in rows:
                if r['seq'] != seq:
                    continue
                c = r['cats'][0]
                lab = NAME[c] if c not in seen else None
                seen.add(c)
                if r.get('uid'):
                    v = tr[(seq, r['uid'])]
                    P = np.array([[float(q['wx']), float(q['wy'])] for q in v])
                    O = np.array([[float(q['wx']), float(q['wy'])] for q in v if q['output'] == '1']).reshape(-1, 2)
                    ax.plot(P[:, 0], P[:, 1], '-', color=COL[c], lw=1.2, alpha=.6, label=lab)
                    ax.plot(O[:, 0], O[:, 1], '.', color=COL[c], ms=5)
                else:
                    ax.plot(r['wx'], r['wy'], 'o', color=COL[c], ms=9, mfc='none', mew=2, label=lab)
                tag = ('%s' % r['out_id']) if r['out_id'] else '#' + r['uid']
                ax.text(r['wx'], r['wy'] + 1.2, '%s %s f%s' % (r['cats'], tag, r['frames']), color=COL[c], fontsize=7,
                        clip_on=True)
            cx, cy = E.mean(0)
            ax.set_xlim(E[:, 0].min() - 10, E[:, 0].max() + 10)
            ax.set_ylim(cy - 25, cy + 25)
            ax.set_aspect('equal')
            ax.grid(alpha=.25)
            ax.set_ylabel('world y [m]')
            ax.legend(fontsize=7, loc='upper right')
        axs[-1, 0].set_xlabel('world x [m]')
        axs[0, 0].set_title('%s test audit (no GT): outputs dark grey = Car, light = Scooter; suspects coloured '
                            '(line = whole track, dots = output rows)' % seq)
        fig.tight_layout()
        for ext in ('png', 'pdf'):
            fig.savefig(out / ('60_audit_%s.%s' % (seq, ext)), dpi=120)
        plt.close(fig)
    from collections import Counter
    print(Counter((r['seq'], r['cats']) for r in rows))


if __name__ == '__main__':
    main(*sys.argv[1:5])
