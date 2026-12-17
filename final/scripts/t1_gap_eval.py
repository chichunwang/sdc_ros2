#!/usr/bin/env python3
"""Offline evaluation only. Compare 10h and 10i without changing either submission.

python scripts/t1_gap_eval.py <10h run> <10i run>
Track01 reappearance is not ground truth. The separate M02 experiment omits the
next 1..5 updates of an already matched track and scores against real Dev centres.
It does not simulate the static camera, occlusion likelihood or activation policy.
"""
import argparse
import csv
import json
import sys
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from create_run import digest  # noqa: E402
from mot.dataset import DATASETS  # noqa: E402
from mot.geometry import transform  # noqa: E402
from mot.pipeline import run_sequence, variant  # noqa: E402
from mot.tracker import OnlineTracker  # noqa: E402
from run_track import load_inputs  # noqa: E402
from t1_compare import INK, load_run, plt, rows, save, setup  # noqa: E402

DEV = DATASETS['02'] / 'development'
sys.path.append(str(DEV))
import metric  # noqa: E402


def coverage(ref, candidate):
    """Compare keys first, then classify additions by baseline reappearance only."""
    base, new = load_run(ref), load_run(candidate)
    if not all(new.get(k) == v for k, v in base.items()):
        raise ValueError('Existing measurements or track identities changed.')
    indices = defaultdict(list)
    for fid, tid, cls in base:
        seq, frame = fid.split('_')
        indices[seq, tid, cls].append(int(frame))
    gaps = []
    for key, ids in indices.items():
        ids.sort()
        gaps.extend((key, a, b) for a, b in zip(ids, ids[1:]) if 1 < b-a <= 6)
    extra = []
    for fid, tid, cls in sorted(new.keys() - base.keys()):
        seq, frame = fid.split('_')
        k = int(frame)
        ids = indices[seq, tid, cls]
        j = bisect_left(ids, k)
        if not j or not 1 <= k-ids[j-1] <= 5:
            raise ValueError(f'Additional report outside the five-frame horizon: {fid}, {tid}')
        a, b = ids[j-1], ids[j] if j < len(ids) else None
        kind = 'last' if b is None else 'short' if b-a <= 6 else 'long'
        extra.append(dict(seq=seq, frame=k, track_id=tid, cls=cls, prev=a, next=b, kind=kind))
    stats = {'existing_verified': len(base), 'added': len(extra), 'by_class': {}}
    for c in ('Car', 'Scooter'):
        stats['by_class'][c] = dict(short_missing=sum(b-a-1 for key, a, b in gaps if key[-1] == c),
                                    **Counter(d['kind'] for d in extra if d['cls'] == c))
    return extra, stats


def dev_forecasts(ref):
    """Use GT solely for scoring copies of recorded states, never inside the tracker."""
    cfg = variant('t1_10h')
    _, det, depth, pro = load_inputs(cfg, 'M02')
    tracker = OnlineTracker(cfg.tracker)
    records, dev = [], {}
    with patch('mot.pipeline.OnlineTracker', return_value=tracker):
        for fr, _, out, _ in run_sequence(DATASETS['02'], 'development', 'M02', cfg, det, depth, pro):
            ids = {o[0] for o in out}
            dev.update({(fr.id, o[0], o[1]): tuple('%.3f' % x for x in o[2:]) for o in out})
            states = [(t.out_id, t.out_cls, t.report.x.copy(), t.report.P.copy())
                      for t in tracker.tracks if t.out_id in ids and t.tsu == 0 and not fr.duplicate]
            records.append((fr, states))
    saved = {(d['Id'], d['track_id'], d['cls']): tuple(d[x] for x in 'xyz')
             for d in rows(ref / 'dev_submission_tracks.csv')}
    if dev != saved:
        raise ValueError('Dev replay differs from the reference run.')
    gt = {r['Id']: json.loads(r['Target']) for r in rows(DEV / 'development_solution.csv')}
    world = {}
    for fr, _ in records:
        g = gt[fr.id]
        world[fr.id] = {(o['cls'], o['id']): transform(fr.T_ref_ego, o['xyz'])[0]
                        for o in g['targets'] if metric.in_scope(o['xyz'], g['calibration'])}
    errors = []
    for k, (fr, states) in enumerate(records):
        labels = list(world[fr.id].items())
        if not states or not labels:
            continue
        # Maximise the number of one-to-one start matches within 2 m; break ties by distance.
        cost = np.array([[np.linalg.norm(x[:3]-pos) if cls == key[0] else np.inf
                          for key, pos in labels] for _, cls, x, _ in states])
        r, c = linear_sum_assignment(np.where(cost <= 2., cost, 1e6))
        for i, j in zip(r, c):
            if cost[i, j] > 2.:
                continue
            key = labels[j][0]
            tid, cls, x, P = states[i]
            prev = fr.timestamp_ns
            for n, (target, _) in enumerate(records[k+1:k+6], 1):
                F, Q = tracker._F_Q((target.timestamp_ns-prev)*1e-9, cls)
                x, P = F @ x, F @ P @ F.T + Q
                prev = target.timestamp_ns
                if key not in world[target.id]:
                    continue
                errors.append(dict(start=fr.id, frame=target.id, track_id=tid, gt_id=key[1], cls=cls, n=n,
                                   initial_m=cost[i, j], rms_m=np.sqrt(np.trace(P[:3, :3])),
                                   error_m=np.linalg.norm(x[:3]-world[target.id][key])))
    return errors


def forecast_stats(errors):
    result = []
    for n in range(1, 6):
        d = [e for e in errors if e['n'] == n]
        row = dict(n=n)
        for key, sub in [('all', d), ('kept', [e for e in d if e['rms_m'] <= 2.]),
                         ('excluded', [e for e in d if e['rms_m'] > 2.])]:
            err = np.array([e['error_m'] for e in sub])
            row[key] = dict(count=len(sub), median_m=float(np.median(err)) if len(sub) else None,
                            p90_m=float(np.percentile(err, 90)) if len(sub) else None,
                            under_2m=float(np.mean(err <= 2.)) if len(sub) else None)
        result.append(row)
    return result


def render(out, extras, stats, forecasts):
    zh = setup()

    def t(cn, en):
        return cn if zh else en

    fig = plt.figure(figsize=(13, 7.6))
    gs = fig.add_gridspec(2, 2, left=.085, right=.96, top=.79, bottom=.15,
                          hspace=.72, wspace=.30, height_ratios=[.65, 1.25])
    fig.text(.05, .93, t('短暫漏偵時，還能追多久？', 'Forecasting through missed detections'), fontsize=21)
    fig.text(.05, .877, t(f'10i 保留 10h 的 {stats["existing_verified"]:,} 筆輸出，另有 {len(extras)} 筆只用先前資訊預測的位置。',
                         f'10i preserves all {stats["existing_verified"]:,} reports and adds {len(extras)} forecasts.'),
             color='#4a6071', fontsize=12)
    a = fig.add_subplot(gs[0, :])
    left = np.zeros(2)
    for key, color, label in [('short', '#087a72', t('空缺 1–5 幀後同 ID 再出現', 'ID returns after 1–5 missing frames')),
                              ('long', '#d79043', t('空缺超過 5 幀', 'Longer gaps')),
                              ('last', '#b34d41', t('未再出現', 'No later return'))]:
        v = np.array([stats['by_class'][c].get(key, 0) for c in ('Scooter', 'Car')])
        a.barh([1, 0], v, left=left, color=color, height=.55, label=label)
        for y, x, w in zip((1, 0), left, v):
            if w:
                a.text(x+w/2, y if w >= 8 else y+.3, str(w), ha='center', va='center' if w >= 8 else 'bottom',
                       color=('white' if color != '#d79043' else INK) if w >= 8 else INK, fontsize=10)
        left += v
    a.set_yticks([1, 0], [t('機車', 'Scooter'), t('汽車', 'Car')])
    a.set(ylim=(-.45, 1.55), xlim=(0, left.max()*1.05))
    a.set_title(t('Track01 新增預測的去向（筆）', 'Track01 extra reports by subsequent reappearance'))
    a.legend(ncol=3, loc='lower right', bbox_to_anchor=(1.01, 1.01), frameon=False, fontsize=10)
    for i, (stat, ylab) in enumerate((('p90_m', t('第 90 百分位誤差（公尺）', '90th percentile error (m)')),
                                      ('under_2m', t('誤差在 2 公尺內（%）', 'Within 2 m (%)')))):
        a = fig.add_subplot(gs[1, i])
        for key, col, label in [('all', '#5278aa', t('全部', 'All')), ('kept', '#087a72', t('通過不確定性檢查', 'Pass uncertainty gate'))]:
            vals = [z[key][stat] for z in forecasts]
            a.plot(range(1, 6), np.array(vals, float)*(100 if i else 1), '.-', ms=10, lw=2.2, color=col, label=label)
        a.grid(axis='y', color='#e5ecee')
        a.set_title('Dev M02   ' + ylab)
        a.set_xticks(range(1, 6))
        a.set_xlabel(t('模擬連續漏偵幀數', 'Simulated missed frames'))
        a.legend(loc='best', fontsize=9, frameon=False)
        if i:
            a.set_ylim(top=101)
    fig.text(.05, .035, t('上圖按 10h 後續輸出分類，無法判定對錯。下圖只評估起點配對成功且當下仍有標註的物件，未模擬靜止相機的遮擋。',
                          'Top: ID reappearance is not GT. Bottom: matched starts with GT at the evaluation frame. No simulated occluders.'),
             fontsize=10, color='#4a6071')
    save(fig, out, '09_short_gaps')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('reference', type=Path)
    ap.add_argument('candidate', type=Path)
    a = ap.parse_args()
    out = a.candidate / 'analysis'
    out.mkdir(exist_ok=True)
    extra, stats = coverage(a.reference, a.candidate)
    forecasts = dev_forecasts(a.reference)
    summary = forecast_stats(forecasts)
    render(out, extra, stats, summary)
    for name, data in [('gap_additions', extra), ('dev_forecasts', forecasts)]:
        with (out / (name + '.csv')).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=data[0].keys())
            w.writeheader()
            w.writerows(data)
    files = [Path(__file__), Path(__file__).with_name('t1_compare.py'), DEV / 'development_solution.csv', DEV / 'metric.py',
             a.reference / 'dev_submission_tracks.csv']
    files += [d / ('submission_1' + s + '.csv') for d in (a.reference, a.candidate) for s in ('', '_tracks')]
    report = dict(baseline=a.reference.name, candidate=a.candidate.name, coverage=stats, forecasts=summary,
                  inputs_sha256={str(f.resolve().relative_to(ROOT)): digest(f) for f in files})
    (out / 'gap_comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(stats))
    print(json.dumps(summary[-1]))


if __name__ == '__main__':
    main()
