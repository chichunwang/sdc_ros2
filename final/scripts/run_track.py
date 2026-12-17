#!/usr/bin/env python3
"""Run the online MOT pipeline, write a run directory, evaluate Dev M02 with the official scorer.

  python scripts/run_track.py --track 02 --kind test   # Dev M02 only (fast iteration)
  python scripts/run_track.py --track 02 --kind full   # Dev M02 + Test M01/M03/M04 -> submission_2.csv
  python scripts/run_track.py --track 01 --kind full   # Dev M02 + Test S01/S02     -> submission_1.csv
  python scripts/run_track.py --track 01 --kind full --variant t1_10g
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
from mot.pipeline import TRACK01_VARIANTS, run_sequence, variant  # noqa: E402
from mot.submission import format_prediction  # noqa: E402
from mot.vision import vision_kind  # noqa: E402

VERSION = 'v1.5-live'


def input_files(cfg, track, role, legacy=True):
    """Files read by cached inference and evaluation, for post-run provenance only."""
    ds = DATASETS[track]
    yield ds / 'frames.csv'
    yield ds / 'validate_submission.py'
    if role == 'development':
        yield ds / 'development/metric.py'
        yield ds / 'development/development_solution.csv'
    cache = ROOT / 'outputs/cache'
    for seq in sequences(ds, role):
        yield ds / 'calibration' / (seq + '.json')
        yield ds / 'ego_pose' / (seq + '.json')
        if not legacy:
            continue
        yield cache / 'det' / cfg.det_tag / (seq + '.json')
        if cfg.rider_memory:
            for tag in ('rider_pose', 'rider_zoom'):
                yield cache / tag / (seq + '.json')
        if vision_kind(cfg):
            yield cache / 'track01_vision' / vision_kind(cfg) / seq / 'manifest.json'
        if cfg.depth_tag and 'net' in cfg.lift.use:
            yield cache / 'depth' / cfg.depth_tag / (seq + '.npz')
        if cfg.scooter_depth_tag:
            yield cache / 'depth' / cfg.scooter_depth_tag / (seq + '.npz')
        if cfg.lift.pro_classes:
            yield cache / 'depth' / cfg.pro_tag / (seq + '.npz')
        if cfg.seg_tag:
            yield cache / 'seg' / cfg.seg_tag / (seq + '.npz')
        if cfg.flow_tag:
            yield cache / 'flow' / cfg.flow_tag / (seq + '.json')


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


def split_steps(ds, role, cfg, info, source):
    if source is not None:
        yield from run_sequence(ds, role, None, cfg, source=source)
        return
    # Explicit offline comparison only. Never selected as a live fallback.
    for seq in sequences(ds, role):
        meta, dets, depth, depth_pro = load_inputs(cfg, seq)
        if cfg.rider_memory:
            for tag in ('rider_pose', 'rider_zoom'):
                path = ROOT / 'outputs/cache' / tag / (seq + '.json')
                info.setdefault('rider_models', {}).setdefault(seq, {})[tag] = json.loads(path.read_text())['meta']
        if cfg.scooter_depth_tag:
            for tag in (cfg.depth_tag, cfg.scooter_depth_tag):
                with np.load(ROOT / 'outputs/cache/depth' / tag / (seq + '.npz'), allow_pickle=False) as z:
                    model_meta = json.loads(str(z['meta']))
                info.setdefault('depth_models', {}).setdefault(seq, {})[tag] = model_meta
        kind = vision_kind(cfg)
        if kind:
            cache = ROOT / 'outputs/cache'
            manifest = cache / 'track01_vision' / kind / seq / 'manifest.json'
            vision_meta = json.loads(manifest.read_text())['meta']
            if kind == 'dino' and vision_meta['det_sha256'] != digest(cache / 'det' / cfg.det_tag / (seq + '.json')):
                raise ValueError('DINOv2 cache does not match detector inputs')
            info.setdefault('vision', {})[seq] = vision_meta
        info['detector'] = {k: meta[k] for k in ('weights', 'imgsz', 'conf', 'iou', 'weights_sha256', 'augment')
                            if k in meta}
        yield from run_sequence(ds, role, seq, cfg, dets, depth, depth_pro)


def committed_rows(path, steps):
    """Commit the current row to the output file before advancing any input iterator."""
    with path.open('x', newline='', encoding='utf8') as dest:
        writer = csv.writer(dest)
        writer.writerow(['Id', 'PredictionString'])
        for step in steps:
            fr, _, objects, _ = step
            writer.writerow([fr.id, format_prediction(objects)])
            dest.flush()
            yield step


def run_split(run, cfg, track, role, sub_name, info, source):
    ds = DATASETS[track]
    det_rows, trk_rows, man_rows, tim_rows = [], [], [], []
    contact_rows, rider_rows, road_rows, layer, box_rows = [], [], [], [], []
    sub = run / sub_name
    steps = split_steps(ds, role, cfg, info, source)
    for fr, meas, out, tm in committed_rows(sub, steps):
        seq = fr.seq
        road_rows.extend(tm.get('road_rows', []))
        layer.extend(tm.get('layer_rows', []))
        box_rows.extend(tm.get('box_rows', []))
        for action, uid, tid, *details in tm.get('rider_events', []):
            rider_rows.append([fr.id, action, uid, tid, json.dumps(details, default=float)])
        man_rows.append([fr.id, seq, fr.index, fr.timestamp_ns, fr.image_sha256, int(fr.duplicate), role])
        tim_rows.append([len(tim_rows), fr.index, fr.timestamp_ns, '%.3f' % tm['lift_ms'], '%.3f' % tm['track_ms']])
        for m in meas:
            if m.contact is not None:
                contact_rows.append(dict(Id=fr.id, cls=m.cls, duplicate=int(fr.duplicate),
                                         detection=len(det_rows), **m.contact))
            det_rows.append([fr.id, m.cls, '%.3f' % m.score, *['%.1f' % v for v in m.box],
                             *['%.3f' % v for v in m.xyz], '%.3f' % m.zc,
                             *['%.3f' % m.cues.get(k, np.nan) for k in ('ground', 'height', 'net', 'pro')],
                             '%.4f' % m.rel_sig, int(m.rider)])
        for tid, cls, x, y, z in out:
            trk_rows.append([fr.id, seq, tid, cls, '%.3f' % x, '%.3f' % y, '%.3f' % z])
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
    if cfg.rider_memory:
        w('rider_events.csv', ['Id', 'event', 'uid', 'track_id', 'details'], rider_rows)
    if box_rows:
        keys = list(dict.fromkeys(k for r in box_rows for k in r))
        w('box_bottom.csv', keys, [[r.get(k) for k in keys] for r in box_rows])
    if layer:
        keys = list(dict.fromkeys(k for r in layer for k in r))
        w('layers.csv', keys, [[r.get(k) for k in keys] for r in layer])
    if road_rows:
        keys = list(dict.fromkeys(k for r in road_rows for k in r))
        w('road_parallax.csv', keys, [[r.get(k) for k in keys] for r in road_rows])
        info.setdefault('road_parallax', {})[tag] = dict(
            rows=len(road_rows), applied=sum(r['applied'] for r in road_rows),
            in_range=sum(r['in_range'] for r in road_rows),
            reasons={k: sum(1 for r in road_rows if r['in_range'] and r['reason'] == k)
                     for k in sorted({r['reason'] for r in road_rows})})
    if contact_rows:
        w('contact.csv', list(contact_rows[0]), [list(r.values()) for r in contact_rows])
        info.setdefault('contact', {})[tag] = {
            key: sum(1 for r in contact_rows if not r['duplicate'] and abs(r[key]) > 1e-8)
            for key in ('risk', 'var_ground', 'var_height', 'shift_px', 'pitch_deg', 'paint')}
    # official validator
    v = subprocess.run([sys.executable, '-B', str(ds / 'validate_submission.py'), str(sub), '--frames',
                        str(ds / 'frames.csv'), '--role', role], capture_output=True, text=True)
    return sub, dict(frames=len(man_rows), objects=len(trk_rows),
                     tracks=len({(r[1], r[2]) for r in trk_rows}), validator_rc=v.returncode,
                     validator=(v.stdout + v.stderr).strip()[-500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--track', choices=['01', '02'], required=True)
    ap.add_argument('--kind', choices=['test', 'full'], default='test')
    ap.add_argument('--note', default='')
    ap.add_argument('--variant', default='default', help="ablation variant, see mot/pipeline.py variant()")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--legacy-cache', action='store_true', help='Offline diagnostics with historical sequence caches')
    mode.add_argument('--replay-from', type=Path, help='Research replay of a completed live run, one packet at a time')
    a = ap.parse_args()
    if a.variant in TRACK01_VARIANTS and a.track != '01':
        ap.error('Track01 recipes require --track 01')
    cfg = variant(a.variant)
    run = create_run(a.kind, a.track)
    info_path = run / 'test_info.json'
    info = json.loads(info_path.read_text())
    info.update(version=VERSION, variant=a.variant, note=a.note, parameters=dataclasses.asdict(cfg), seed=None,
                status='running', timings_seconds={})
    info['input_mode'] = 'legacy' if a.legacy_cache else 'replay' if a.replay_from else 'live'
    if a.variant in TRACK01_VARIANTS:
        info['expanded_variant'] = TRACK01_VARIANTS[a.variant]
    info_path.write_text(json.dumps(info, indent=2, default=str))
    try:
        t0 = time.time()
        source = None
        if not a.legacy_cache:
            from scripts.live_inputs import LiveInputs, ReplayInputs
            source = ReplayInputs(cfg, a.replay_from) if a.replay_from else LiveInputs(cfg, run)
            info.update(models=source.meta, detector=source.meta['detector'], seed=0,
                        replay_from=str(a.replay_from) if a.replay_from else None)
            info['timings_seconds']['init'] = round(time.time()-t0, 2)
            info_path.write_text(json.dumps(info, indent=2, default=str))
            t0 = time.time()
        dev_sub, dev_stats = run_split(run, cfg, '02', 'development', 'dev_submission.csv', info, source)
        info['timings_seconds']['dev_pipeline'] = round(time.time() - t0, 2)
        info['dev_stats'] = dev_stats
        info['frame_count'] = dev_stats['frames']
        info['dev_sha256'] = digest(dev_sub)
        if dev_stats['validator_rc'] != 0:
            raise ValueError(dev_stats['validator'])
        t0 = time.time()
        info['dev_hota'] = evaluate_dev(dev_sub)
        info['timings_seconds']['dev_eval'] = round(time.time() - t0, 2)
        if a.kind == 'full':
            t0 = time.time()
            name = 'submission_1.csv' if a.track == '01' else 'submission_2.csv'
            sub, st = run_split(run, cfg, a.track, 'test', name, info, source)
            info['timings_seconds']['test_pipeline'] = round(time.time() - t0, 2)
            info['test_stats'] = st
            info['submission_sha256'] = digest(sub)
            info['frame_count'] = st['frames']
            if st['validator_rc'] != 0:
                raise ValueError(st['validator'])
        t0 = time.time()
        paths = set(input_files(cfg, '02', 'development', a.legacy_cache))
        if a.kind == 'full':
            paths.update(input_files(cfg, a.track, 'test', a.legacy_cache))
        if source is not None:
            features = (a.replay_from or run) / 'features'
            for tag in (['dev_submission', name[:-4]] if a.kind == 'full' else ['dev_submission']):
                with (run / (tag + '_frame_manifest.csv')).open() as f:
                    paths.update((features / (row['Id'] + '.npz')).resolve() for row in csv.DictReader(f))
        info['input_sha256'] = {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}
        info['timings_seconds']['hash_inputs'] = round(time.time() - t0, 2)
        info['status'] = 'done'
    except Exception as exc:  # noqa: BLE001 - keep the failure in the run record
        info['status'] = 'failed'
        info['error'] = traceback.format_exc()
        print(info['error'])
    info_path.write_text(json.dumps(info, indent=2, default=str))
    if info['status'] == 'failed':
        raise SystemExit(1)
    # Plot only finalised outputs. A plotting failure must not invalidate a successful run.
    t0 = time.time()
    try:
        from analyze_run import main as analyze
        analyze(run)
    except Exception:
        (run / 'analysis').mkdir(exist_ok=True)
        (run / 'analysis/analysis_status.json').write_text(json.dumps(
            dict(status='failed', error=traceback.format_exc()), indent=2))
    info['analysis'] = 'incomplete' if (run / 'analysis/analysis_status.json').exists() else 'done'
    info['timings_seconds']['analysis'] = round(time.time() - t0, 2)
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
