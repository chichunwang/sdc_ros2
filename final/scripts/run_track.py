#!/usr/bin/env python3
"""Run the online MOT pipeline, write a run directory, evaluate Dev M02 with the official scorer.

  python scripts/run_track.py --track 02 --kind test   # Dev M02 only (fast iteration)
  python scripts/run_track.py --track 02 --kind full   # Dev M02 + Test M01/M03/M04 -> submission_2.csv
  python scripts/run_track.py --track 01 --kind full   # Dev M02 + Test S01/S02     -> submission_1.csv
Pipeline constants live in mot/pipeline.py, mot/lift.py and mot/tracker.py (fixed code, no seed needed:
cached detector/depth outputs are deterministic per image; the tracker is deterministic).
"""
import argparse
import csv
import dataclasses
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from create_run import create_run, digest  # noqa: E402
from mot.dataset import DATASETS, sequences  # noqa: E402
from mot.detect import load_cache  # noqa: E402
from mot.evaluate import evaluate_dev  # noqa: E402
from mot.pipeline import run_sequence, variant  # noqa: E402
from mot.submission import write_submission  # noqa: E402

VERSION = 'v0.7-static-image-cue'


def load_inputs(cfg, seq):
    meta, dets = load_cache(ROOT / 'outputs/cache/det' / cfg.det_tag / ('%s.json' % seq))
    depth = None
    if cfg.depth_tag and 'net' in cfg.lift.use:
        z = np.load(ROOT / 'outputs/cache/depth' / cfg.depth_tag / ('%s.npz' % seq))
        depth = dict(zip(z['ids'], z['depth']))
    depth_pro = None
    if cfg.lift.pro_classes:
        z = np.load(ROOT / 'outputs/cache/depth' / cfg.pro_tag / ('%s.npz' % seq))
        depth_pro = dict(zip(z['ids'], z['depth']))
    return meta, dets, depth, depth_pro


def run_split(run, cfg, track, role, sub_name, info):
    ds = DATASETS[track]
    frames_out, det_rows, trk_rows, man_rows, tim_rows = [], [], [], [], []
    for seq in sequences(ds, role):
        meta, dets, depth, depth_pro = load_inputs(cfg, seq)
        info['detector'] = {k: meta[k] for k in ('weights', 'imgsz', 'conf', 'iou', 'weights_sha256')}
        for fr, meas, out, tm in run_sequence(ds, role, seq, cfg, dets, depth, depth_pro):
            frames_out.append((fr.id, out))
            man_rows.append([fr.id, seq, fr.index, fr.timestamp_ns, fr.image_sha256, int(fr.duplicate), role])
            tim_rows.append([len(tim_rows), fr.index, fr.timestamp_ns, '%.3f' % tm['lift_ms'], '%.3f' % tm['track_ms']])
            for m in meas:
                det_rows.append([fr.id, m.cls, '%.3f' % m.score, *['%.1f' % v for v in m.box],
                                 *['%.3f' % v for v in m.xyz], '%.3f' % m.zc,
                                 *['%.3f' % m.cues.get(k, np.nan) for k in ('ground', 'height', 'net', 'pro')],
                                 '%.4f' % m.rel_sig, int(m.rider)])
            for tid, cls, x, y, z in out:
                trk_rows.append([fr.id, seq, tid, cls, '%.3f' % x, '%.3f' % y, '%.3f' % z])
    sub = run / sub_name
    write_submission(sub, frames_out)
    tag = sub_name.replace('.csv', '')

    def w(name, header, rows):
        with open(run / ('%s_%s' % (tag, name)), 'w', newline='') as f:
            cw = csv.writer(f)
            cw.writerow(header)
            cw.writerows(rows)
    w('frame_manifest.csv', ['Id', 'sequence', 'frame', 'timestamp_ns', 'image_sha256', 'duplicate', 'role'], man_rows)
    w('timings.csv', ['idx', 'original_idx', 'timestamp_ns', 'lift_ms', 'track_ms'], tim_rows)
    w('detections.csv', ['Id', 'cls', 'score', 'x1', 'y1', 'x2', 'y2', 'x', 'y', 'z', 'zc',
                         'z_ground', 'z_height', 'z_net', 'z_pro', 'rel_sig', 'rider'], det_rows)
    w('tracks.csv', ['Id', 'sequence', 'track_id', 'cls', 'x', 'y', 'z'], trk_rows)
    # official validator
    v = subprocess.run([sys.executable, '-B', str(ds / 'validate_submission.py'), str(sub), '--frames',
                        str(ds / 'frames.csv'), '--role', role], capture_output=True, text=True)
    return sub, dict(frames=len(frames_out), objects=sum(len(o) for _, o in frames_out),
                     tracks=len({(r[1], r[2]) for r in trk_rows}), validator_rc=v.returncode,
                     validator=(v.stdout + v.stderr).strip()[-500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--track', choices=['01', '02'], required=True)
    ap.add_argument('--kind', choices=['test', 'full'], default='test')
    ap.add_argument('--note', default='')
    ap.add_argument('--variant', default='default', help="ablation variant, see mot/pipeline.py variant()")
    a = ap.parse_args()
    cfg = variant(a.variant)
    run = create_run(a.kind, a.track)
    info_path = run / 'test_info.json'
    info = json.loads(info_path.read_text())
    info.update(version=VERSION, variant=a.variant, note=a.note, parameters=dataclasses.asdict(cfg), seed=None,
                status='running', timings_seconds={})
    info_path.write_text(json.dumps(info, indent=2, default=str))
    try:
        t0 = time.time()
        dev_sub, dev_stats = run_split(run, cfg, '02', 'development', 'dev_submission.csv', info)
        info['timings_seconds']['dev_pipeline'] = round(time.time() - t0, 2)
        info['dev_stats'] = dev_stats
        t0 = time.time()
        info['dev_hota'] = evaluate_dev(dev_sub)
        info['timings_seconds']['dev_eval'] = round(time.time() - t0, 2)
        if a.kind == 'full':
            t0 = time.time()
            name = 'submission_1.csv' if a.track == '01' else 'submission_2.csv'
            sub, st = run_split(run, cfg, a.track, 'test', name, info)
            info['timings_seconds']['test_pipeline'] = round(time.time() - t0, 2)
            info['test_stats'] = st
            info['submission_sha256'] = digest(sub)
            info['frame_count'] = st['frames']
        info['status'] = 'done'
    except Exception as exc:  # noqa: BLE001 - keep the failure in the run record
        info['status'] = 'failed'
        info['error'] = traceback.format_exc()
        print(info['error'])
    info_path.write_text(json.dumps(info, indent=2, default=str))
    h = info.get('dev_hota', {})
    if h:
        c = h['classes']
        print('%s  Dev HOTA %.2f  (Car %.2f / Scooter %.2f)  DetA %.3f AssA %.3f  TP %d FP %d FN %d IDSW %d' % (
            run.name, h['score'], 100 * c['Car']['HOTA'], 100 * c['Scooter']['HOTA'], h['DetA'], h['AssA'],
            h['TP'], h['FP'], h['FN'], h['IDSW']))
    for k in ('dev_stats', 'test_stats'):
        if k in info:
            print(k, {kk: vv for kk, vv in info[k].items() if kk != 'validator'}, info[k]['validator'][-80:])


if __name__ == '__main__':
    main()
