#!/usr/bin/env python3
"""Cross-check mot/hota.py against the official Local Evaluator (development/metric.py) on M02.

    scripts/dev.sh exec python scripts/check_hota_official.py

Builds perturbed versions of the Development GT (noise, ID switches/merges, misses, false
positives, predictions on IGNORE objects, out-of-scope predictions, class swaps), writes each
as a submission CSV, scores it with both evaluators and compares the score and the per-alpha
HOTA/DetA/AssA curves. These are evaluator tests only: GT-derived predictions are never a method.
Creates outputs/run/track00_test_YYMMDDHHmm with results.csv, test_info.json and analysis/.
"""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import time
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from create_run import create_run, digest  # noqa: E402
from mot.devset import DEV_SOLUTION, load_solution, score_submission  # noqa: E402
from mot.geometry import scope_from_calibration  # noqa: E402
from mot.submission import validate_submission, write_submission  # noqa: E402

TOL = 1e-9


def load_official():
    path = DEV_SOLUTION.parent / 'metric.py'
    spec = importlib.util.spec_from_file_location('official_metric', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


def official_scores(metric, sub_path):
    sol = pd.read_csv(DEV_SOLUTION, dtype=str, keep_default_na=False)
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    score = metric.score(sol, sub, 'Id')
    truth, pred = metric.decode_records(sol, sub)
    r = list(metric.evaluate(truth, pred)['tracks'].values())[0]
    return score, r


def scenarios(ids, gt, calibs, rng):
    """Yield (name, frames) where frames = [(frame_id, [(tid, cls, x, y, z)])]."""
    seq = 'M02'
    G = gt[seq]
    scope = scope_from_calibration(calibs[seq])

    def build(fn):
        return [(fid, fn(t, objs)) for t, (fid, objs) in enumerate(zip(ids, G))]

    def track(o, xyz=None, tid=None, cls=None):
        x = o['xyz'] if xyz is None else xyz
        return (tid or 'g%s' % o['id'], cls or o['cls'], float(x[0]), float(x[1]), float(x[2]))

    T = lambda objs: [o for o in objs if o['status'] == 'TRACK']
    I = lambda objs: [o for o in objs if o['status'] == 'IGNORE']
    noise = lambda s: rng.normal(0, s, 3)

    yield 'empty', build(lambda t, objs: [])
    yield 'oracle', build(lambda t, objs: [track(o) for o in T(objs)])
    for s in (0.3, 1.0, 2.0):
        yield 'noise_%.1f' % s, build(lambda t, objs, s=s: [track(o, np.add(o['xyz'], noise(s))) for o in T(objs)])
    yield 'noise1_idswitch_every40', build(
        lambda t, objs: [track(o, np.add(o['xyz'], noise(1.0)), tid='g%s_%d' % (o['id'], t // 40)) for o in T(objs)])
    uniq = sorted({(o['cls'], str(o['id'])) for objs in G for o in T(objs)})
    pair = {k: 'm%s%d' % (k[0], n // 2) for n, k in enumerate(uniq)}

    def merged(t, objs):
        out, used = [], set()
        for o in T(objs):
            tid = pair[(o['cls'], str(o['id']))]
            if tid not in used:  # two merged GT tracks visible together: keep only one
                used.add(tid)
                out.append(track(o, np.add(o['xyz'], noise(1.0)), tid=tid))
        return out
    yield 'noise1_merge_pairs', build(merged)
    yield 'noise1_drop30', build(lambda t, objs: [track(o, np.add(o['xyz'], noise(1.0))) for o in T(objs)
                                                  if rng.random() > 0.3])
    for off in (0.0, 1.5, 1.99, 2.5):
        yield 'oracle_plus_ignore_off%.2f' % off, build(
            lambda t, objs, off=off: [track(o) for o in T(objs)] +
            [track(o, np.add(o['xyz'], [off, 0, 0]), tid='i%s' % o['id']) for o in I(objs)])
    yield 'noise1_plus_ignore_noise1', build(
        lambda t, objs: [track(o, np.add(o['xyz'], noise(1.0))) for o in T(objs)] +
        [track(o, np.add(o['xyz'], noise(1.0)), tid='i%s' % o['id']) for o in I(objs)])
    yield 'ignore_only_wrong_class', build(
        lambda t, objs: [track(o, tid='i%s' % o['id'], cls='Scooter' if o['cls'] == 'Car' else 'Car') for o in I(objs)])

    def edge(t, objs):
        out = [track(o, np.add(o['xyz'], noise(0.5))) for o in T(objs)]
        out += [('far', 'Car', 85.0, 0.0, 0.0), ('back', 'Car', -3.0, 0.0, 0.0), ('side', 'Scooter', 10.0, 30.0, 0.0)]
        # points straddling the image border (in or out depending on distortion): x=20, y around the FOV edge
        for k, y in enumerate(np.linspace(13.0, 15.5, 6)):
            out.append(('edge%d' % k, 'Car', 20.0, float(y), -1.0))
        return out
    yield 'noise05_out_of_scope_and_fov_edge', build(edge)
    yield 'noise05_class_swap_odd', build(
        lambda t, objs: [track(o, np.add(o['xyz'], noise(0.5)),
                               cls=('Scooter' if o['cls'] == 'Car' else 'Car') if zlib.crc32(str(o['id']).encode()) % 2 else None,
                               tid='g%s_%s' % (o['id'], 'sw' if zlib.crc32(str(o['id']).encode()) % 2 else 'k'))
                         for o in T(objs)])

    fp_base = {}

    def random_fp(t, objs):
        out = [track(o, np.add(o['xyz'], noise(0.7))) for o in T(objs)]
        for k in range(rng.poisson(2)):
            p = np.array([rng.uniform(3, 70), rng.uniform(-20, 20), rng.uniform(-2, 1)])
            out.append(('fp%d_%d' % (t, k), 'Car' if rng.random() < 0.6 else 'Scooter', *map(float, p)))
        # one persistent fake track (like a long-term parked car)
        b = fp_base.setdefault('p', np.array([25.0, -6.0, -0.8]))
        out.append(('parked', 'Car', *map(float, b + noise(0.2))))
        return out
    yield 'noise07_random_fp_and_parked', build(random_fp)
    yield 'oracle_in_scope_count_check', build(lambda t, objs: [track(o) for o in T(objs) if scope(np.array([o['xyz']]))[0]])


def main():
    run = create_run('test', '00')
    t0 = time.time()
    metric, metric_path = load_official()
    ids, gt, calibs = load_solution()
    rng = np.random.default_rng(0)
    subs = run / 'submissions'
    subs.mkdir()
    rows, curves = [], {}
    for name, frames in scenarios(ids, gt, calibs, rng):
        path = subs / ('%s.csv' % name)
        write_submission(path, frames)
        problems = validate_submission(path, ids)
        off_score, off = official_scores(metric, path)
        mine = score_submission(path)
        cur = {}
        diff_curve = 0.0
        for cls in ('Car', 'Scooter'):
            oc = off['classes'][cls]
            h_off = np.asarray(oc['hota_curve'])
            diff_curve = max(diff_curve, float(np.abs(h_off - mine[cls]['HOTA_alpha']).max()),
                             float(np.abs(np.asarray(oc['HOTA_TP']) - mine[cls]['TP']).max()),
                             float(np.abs(np.asarray(oc['HOTA_FP']) - mine[cls]['FP']).max()),
                             float(np.abs(np.asarray(oc['HOTA_FN']) - mine[cls]['FN']).max()))
            cur[cls] = dict(official=h_off.tolist(), mine=mine[cls]['HOTA_alpha'].tolist())
        curves[name] = cur
        row = dict(scenario=name, valid='ok' if not problems else ';'.join(problems[:3]),
                   official=off_score, mine=mine['score'], abs_diff=abs(off_score - mine['score']),
                   max_curve_or_count_diff=diff_curve,
                   car_official=off['classes']['Car']['HOTA'], car_mine=mine['Car']['HOTA'],
                   scooter_official=off['classes']['Scooter']['HOTA'], scooter_mine=mine['Scooter']['HOTA'],
                   absorbed_alpha050=int(mine['Car']['absorbed'][9] + mine['Scooter']['absorbed'][9]))
        rows.append(row)
        print('%-36s official=%9.5f mine=%9.5f diff=%.2e curve/count diff=%.2e absorbed@0.5=%d'
              % (name, off_score, mine['score'], row['abs_diff'], diff_curve, row['absorbed_alpha050']))
    with open(run / 'results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (run / 'curves.json').write_text(json.dumps(curves) + '\n')
    worst = max(r['abs_diff'] for r in rows)
    worst_curve = max(r['max_curve_or_count_diff'] for r in rows)
    status = 'pass' if worst <= TOL and worst_curve <= TOL else 'mismatch'
    info = json.loads((run / 'test_info.json').read_text())
    info.update(status=status, version='hota_official_crosscheck_v1', seed=0, frame_count=len(ids),
                parameters=dict(tolerance=TOL, scenarios=[r['scenario'] for r in rows]),
                input_sha256={'development_solution.csv': digest(DEV_SOLUTION), 'metric.py': digest(metric_path)},
                timings_seconds=dict(total=round(time.time() - t0, 2)), max_abs_score_diff=worst,
                max_curve_or_count_diff=worst_curve, score_source='official metric.py vs mot/hota.py (local)')
    (run / 'test_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n')
    print('status=%s max |score diff|=%.3e max curve/count diff=%.3e -> %s' % (status, worst, worst_curve, run))


if __name__ == '__main__':
    main()
