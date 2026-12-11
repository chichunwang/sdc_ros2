#!/usr/bin/env python3
"""Diagnostics only (Track01, no GT): hindsight audit of a tracker trace from scripts/t1_trace.py.

  python scripts/t1_audit.py outputs/cache/t1/<name> [--ref outputs/cache/t1/<other>]

The whole-sequence ("hindsight") motion of each track is used here only to *describe* the online output:
which tracks moved at some time (likely TRACK in the GT policy) and how many of their frames we did not output,
and which tracks never moved (likely parked, not in GT) but were output. It never feeds the predictions.
Writes <dir>/audit/{tracks.csv, summary.json, timeline_<seq>.png, bev_<seq>.png}.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COL = {'Car': 'tab:blue', 'Scooter': 'tab:orange'}
FX = 1040.18


def load(d):
    rows = list(csv.DictReader(open(Path(d) / 'trace.csv')))
    by = defaultdict(list)
    for r in rows:
        by[(r['seq'], int(r['uid']))].append(r)
    return by


def f(r, k):
    try:
        return float(r[k])
    except (ValueError, KeyError):
        return np.nan


def summarize(by, v_move=1.0, dur=3):
    out = []
    for (seq, uid), rs in by.items():
        upd = [r for r in rs if r['tsu'] == '0' and r['dup'] == '0']
        if not upd:
            continue
        fr = np.array([int(r['frame']) for r in upd])
        uc = np.array([0.5 * (f(r, 'x1') + f(r, 'x2')) for r in upd])
        h = np.array([f(r, 'y2') - f(r, 'y1') for r in upd])
        z = np.array([f(r, 'rng') for r in upd])
        wx = np.array([f(r, 'wx') for r in upd])
        wy = np.array([f(r, 'wy') for r in upd])
        # hindsight image motion (diagnostic): a 0.5 s window counts as "moving" when the box centre column
        # (lateral) or the log box height (radial) changes by >= 0.5 m (1 m/s) AND by clearly more than the box
        # jitter (>= 6 px lateral / >= 6 % height); first_move = first frame of such a window
        moved_lat, first_move = 0, -1
        if len(fr) >= 6:
            k = 5
            ucs = np.array([np.median(uc[max(0, i - 2):i + 3]) for i in range(len(uc))])
            lhs = np.array([np.median(np.log(h[max(0, i - 2):i + 3])) for i in range(len(h))])
            for i in range(len(fr) - k):
                dtf = fr[i + k] - fr[i]
                if not 0 < dtf <= 2 * k:
                    continue
                zz = np.median(z[i:i + k + 1])
                du, dl = abs(ucs[i + k] - ucs[i]), abs(lhs[i + k] - lhs[i])
                lat = du * zz / FX >= 0.5 * dtf / k and du >= 6
                rad = dl * zz >= 0.5 * dtf / k and dl >= 0.06 and dl * np.median(h[i:i + k + 1]) >= 4
                if lat or rad:
                    moved_lat += 1
                    if first_move < 0:
                        first_move = int(fr[i])
        span_w = float(np.hypot(np.ptp(wx), np.ptp(wy))) if len(wx) > 1 else 0.0
        out_rows = [r for r in rs if r['output'] == '1']
        first_out = int(out_rows[0]['frame']) if out_rows else -1
        conf_rows = [r for r in rs if int(r['hits']) >= 3]
        first_conf = int(conf_rows[0]['frame']) if conf_rows else -1
        held = sum(1 for r in rs if r['active'] == '1' and r['output'] == '0' and r['tsu'] == '0' and r['img_state'] == 'static')
        cls = max(set(r['cls'] for r in rs), key=lambda c: sum(1 for r in rs if r['cls'] == c))
        out.append(dict(seq=seq, uid=uid, cls=cls, out_id=out_rows[0]['out_id'] if out_rows else '',
                        birth=int(rs[0]['frame']), death=int(rs[-1]['frame']), n_upd=len(upd), first_conf=first_conf,
                        first_out=first_out, n_out=len(out_rows), act_by=next((r['act_by'] for r in rs if r['act_by']), ''),
                        rng_med=float(np.nanmedian(z)), u_span=float(np.ptp(uc)), h_med=float(np.median(h)),
                        world_span=span_w, moved_win=moved_lat, hind_moving=int(moved_lat >= dur and float(np.nanmedian(z)) <= 60), first_move=first_move,
                        held=held,
                        # frames updated & confirmed & within 55 m but not output (only meaningful for movers)
                        miss_upd=sum(1 for r in upd if int(r['hits']) >= 3 and f(r, 'rng') <= 55 and r['output'] == '0'),
                        pre_out_upd=sum(1 for r in upd if f(r, 'rng') <= 55 and (first_out < 0 or int(r['frame']) < first_out)),
                        wait_upd=sum(1 for r in upd if f(r, 'rng') <= 55 and int(r['frame']) < first_move and (first_out < 0 or int(r['frame']) < first_out)),
                        late_upd=sum(1 for r in upd if f(r, 'rng') <= 55 and int(r['frame']) >= first_move >= 0 and (first_out < 0 or int(r['frame']) < first_out))))
    return out


def timeline(tracks, by, seq, path):
    ts = sorted([t for t in tracks if t['seq'] == seq and t['n_upd'] >= 3], key=lambda t: t['birth'])
    fig, ax = plt.subplots(figsize=(14, max(4, 0.12 * len(ts) + 1)))
    for i, t in enumerate(ts):
        rs = by[(seq, t['uid'])]
        frs = [int(r['frame']) for r in rs]
        ax.plot([min(frs), max(frs)], [i, i], color='0.8', lw=1)
        o = [int(r['frame']) for r in rs if r['output'] == '1']
        if o:
            ax.scatter(o, [i] * len(o), s=3, color=COL[t['cls']], marker='s')
        hd = [int(r['frame']) for r in rs if r['active'] == '1' and r['output'] == '0' and r['tsu'] == '0']
        if hd:
            ax.scatter(hd, [i] * len(hd), s=3, color='purple', marker='s')
        lab = '%d%s %s %.0fm' % (t['uid'], '*' if t['hind_moving'] else '', t['cls'][0], t['rng_med'])
        ax.text(max(frs) + 2, i, lab, fontsize=5, va='center', color='red' if t['hind_moving'] else 'k')
    ax.set_xlabel('frame')
    ax.set_ylabel('track (sorted by birth); * = moved in hindsight (diagnostic)')
    ax.set_title('%s: grey alive, colour = output, purple = active but not output (held / range)' % seq)
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)


def bev(tracks, by, seq, path):
    fig, ax = plt.subplots(figsize=(9, 9))
    for t in tracks:
        if t['seq'] != seq or t['n_upd'] < 3:
            continue
        rs = by[(seq, t['uid'])]
        ex = np.array([f(r, 'ex') for r in rs])
        ey = np.array([f(r, 'ey') for r in rs])
        o = np.array([r['output'] == '1' for r in rs])
        ax.plot(ey, ex, color='0.85', lw=0.6)
        if o.any():
            ax.plot(ey[o], ex[o], '.', ms=1.5, color=COL[t['cls']])
            k = np.flatnonzero(o)[0]
            ax.text(ey[k], ex[k], str(t['out_id']), fontsize=5)
    ax.set_xlim(35, -35)
    ax.set_ylim(0, 80)
    ax.set_aspect('equal')
    ax.set_xlabel('ego y (m, left +)')
    ax.set_ylabel('ego x (m)')
    ax.set_title('%s BEV: grey all tracks, colour = output' % seq)
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace_dir')
    a = ap.parse_args()
    d = Path(a.trace_dir)
    by = load(d)
    tracks = summarize(by)
    out = d / 'audit'
    out.mkdir(exist_ok=True)
    keys = list(tracks[0].keys())
    with open(out / 'tracks.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(sorted(tracks, key=lambda t: (t['seq'], t['birth'])))
    summ = {}
    for seq in sorted({t['seq'] for t in tracks}):
        T = [t for t in tracks if t['seq'] == seq]
        mv = [t for t in T if t['hind_moving']]
        st = [t for t in T if not t['hind_moving']]
        summ[seq] = dict(
            tracks=len(T), output_tracks=sum(1 for t in T if t['n_out']),
            out_rows=sum(t['n_out'] for t in T),
            movers=len(mv), movers_output=sum(1 for t in mv if t['n_out']),
            movers_out_rows=sum(t['n_out'] for t in mv),
            movers_missed_rows_confirmed=sum(t['miss_upd'] for t in mv),
            movers_pre_output_rows=sum(t['pre_out_upd'] for t in mv),
            movers_wait_rows=sum(t['wait_upd'] for t in mv), movers_late_rows=sum(t['late_upd'] for t in mv),
            movers_never_output=[(t['uid'], t['cls'], round(t['rng_med']), t['n_upd']) for t in mv if not t['n_out']],
            still_out_tracks=[(t['uid'], t['out_id'], t['cls'], round(t['rng_med']), t['n_out']) for t in st if t['n_out']],
            still_out_rows=sum(t['n_out'] for t in st))
        timeline(tracks, by, seq, out / ('timeline_%s.png' % seq))
        bev(tracks, by, seq, out / ('bev_%s.png' % seq))
    (out / 'summary.json').write_text(json.dumps(summ, indent=1))
    for seq, s in summ.items():
        print(seq, {k: v for k, v in s.items() if not isinstance(v, list)})
        print('  movers never output:', s['movers_never_output'][:30])
        print('  still but output   :', s['still_out_tracks'][:30])


if __name__ == '__main__':
    main()
