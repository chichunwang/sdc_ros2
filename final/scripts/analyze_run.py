#!/usr/bin/env python3
"""Read-only analysis charts for a run: outputs/run/<run>/analysis/.

01_bev_tracks       world-frame BEV of output tracks (+ Dev GT TRACK / IGNORE), ego path
02_detection_stats  per-frame measurement / output counts, class mix, range histogram
03_timing           per-frame lift / track time
04_hota_breakdown   (Dev) HOTA / DetA / AssA vs alpha, Car vs Scooter
05_error_vs_range   (Dev) centre error of the nearest output vs GT range; measurement depth error by cue
06_track_timeline   (Dev) GT tracks vs output tracks over frames (coverage / ID fragmentation)
07_fan_bev          metric camera footprint, ground texture, Car and Scooter, 35 m reference
Charts never modify predictions. Failures are written to analysis_status.json.
"""
import csv
import json
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from create_run import digest  # noqa: E402
from mot.dataset import DATASETS, iter_frames  # noqa: E402

COL = {'Car': 'tab:blue', 'Scooter': 'tab:orange'}


def read_csv(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def save(fig, out, name, made):
    for ext in ('png', 'pdf'):
        fig.savefig(out / ('%s.%s' % (name, ext)), dpi=130, bbox_inches='tight')
    plt.close(fig)
    made.append(name)


def poses_for(track, role, seqs):
    P = {}
    for fr in iter_frames(DATASETS[track], role, only_seq=seqs):
        P[fr.id] = fr.T_ref_ego
    return P


def to_world(T, xyz):
    return T[:3, :3] @ np.asarray(xyz, float) + T[:3, 3]


def bev(out, tag, trk, poses, gt, made):
    seqs = sorted({r['sequence'] for r in trk} | {fid.rsplit('_', 1)[0] for fid in poses})
    for seq in seqs:
        fig, ax = plt.subplots(figsize=(10, 9))
        ids = sorted(k for k in poses if k.startswith(seq + '_'))
        ego = np.array([poses[k][:3, 3] for k in ids])
        ax.plot(ego[:, 0], ego[:, 1], 'k-', lw=2, label='ego path')
        if gt:
            for kind, mk, c in (('targets', '-', 'green'), ('ignore', ':', 'red')):
                tr = defaultdict(list)
                for fid in ids:
                    for o in gt.get(fid, {}).get(kind, []):
                        tr[o['id']].append(to_world(poses[fid], o['xyz']))
                for k, v in tr.items():
                    v = np.array(v)
                    ax.plot(v[:, 0], v[:, 1], mk, color=c, lw=3, alpha=0.35)
                    ax.text(v[-1, 0], v[-1, 1], k, fontsize=6, color=c, clip_on=True)
            ax.plot([], [], '-', color='green', lw=3, alpha=0.35, label='GT TRACK')
            ax.plot([], [], ':', color='red', lw=3, alpha=0.5, label='GT IGNORE')
        tr = defaultdict(list)
        for r in trk:
            if r['sequence'] == seq:
                tr[(r['track_id'], r['cls'])].append(to_world(poses[r['Id']], [float(r['x']), float(r['y']), float(r['z'])]))
        for (tid, cls), v in tr.items():
            v = np.array(v)
            ax.plot(v[:, 0], v[:, 1], '.-', ms=2, lw=0.8, color=COL[cls])
            ax.text(v[0, 0], v[0, 1], tid, fontsize=6, color=COL[cls], clip_on=True)
        for c in COL:
            ax.plot([], [], '.-', color=COL[c], label='output %s' % c)
        ax.set_aspect('equal')
        ax.set_xlabel('world x (m)')
        ax.set_ylabel('world y (m)')
        ax.set_title('%s %s: world-frame BEV (%d output tracks)' % (tag, seq, len(tr)))
        ax.legend(fontsize=7, loc='best')
        ax.grid(alpha=0.3)
        # zoomed tiles along the ego path (80 m windows) so roadside objects stay readable
        lo, hi = ego.min(0) - 30, ego.max(0) + 30
        span = max(hi - lo)
        n = int(np.ceil(span / 80.0))
        if n > 1:
            fig.set_size_inches(12, 12)
            fig.savefig(out / ('01_bev_tracks_%s_%s_overview.png' % (tag, seq)), dpi=130, bbox_inches='tight')
            main_axis = int(np.argmax(hi - lo))
            for k in range(n):
                a0 = lo[main_axis] + 80 * k
                ax.set_xlim(a0, a0 + 80) if main_axis == 0 else ax.set_ylim(a0, a0 + 80)
                sel = (ego[:, main_axis] >= a0) & (ego[:, main_axis] < a0 + 80)
                if sel.any():
                    c = ego[sel, 1 - main_axis].mean()
                    ax.set_ylim(c - 30, c + 30) if main_axis == 0 else ax.set_xlim(c - 30, c + 30)
                fig.savefig(out / ('01_bev_tracks_%s_%s_tile%d.png' % (tag, seq, k)), dpi=130, bbox_inches='tight')
            ax.autoscale()
        save(fig, out, '01_bev_tracks_%s_%s' % (tag, seq), made)


def det_stats(out, tag, det, trk, man, made):
    ids = [r['Id'] for r in man]
    nd = defaultdict(lambda: defaultdict(int))
    nt = defaultdict(lambda: defaultdict(int))
    for r in det:
        nd[r['Id']][r['cls']] += 1
    for r in trk:
        nt[r['Id']][r['cls']] += 1
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    x = np.arange(len(ids))
    for c in COL:
        axs[0, 0].plot(x, [nd[i][c] for i in ids], color=COL[c], lw=0.8, label='meas %s' % c)
        axs[0, 0].plot(x, [nt[i][c] for i in ids], '--', color=COL[c], lw=0.8, label='output %s' % c)
    axs[0, 0].set_title('per-frame counts (frame index over all sequences)')
    axs[0, 0].legend(fontsize=7)
    for c in COL:
        zc = [float(r['zc']) for r in det if r['cls'] == c]
        axs[0, 1].hist(zc, bins=40, range=(0, 80), alpha=0.5, color=COL[c], label=c)
    axs[0, 1].set_title('measurement camera depth')
    axs[0, 1].legend()
    for c in COL:
        s = [float(r['score']) for r in det if r['cls'] == c]
        axs[1, 0].hist(s, bins=40, range=(0, 1), alpha=0.5, color=COL[c], label=c)
    axs[1, 0].set_title('detection score')
    for c in COL:
        xy = np.array([[float(r['x']), float(r['y'])] for r in trk if r['cls'] == c] or np.zeros((0, 2)))
        if len(xy):
            axs[1, 1].scatter(xy[:, 1], xy[:, 0], s=2, color=COL[c], alpha=0.4, label=c)
    axs[1, 1].invert_xaxis()
    axs[1, 1].set_xlabel('ego y (m, left)')
    axs[1, 1].set_ylabel('ego x (m)')
    axs[1, 1].set_title('output positions in ego frame')
    fig.suptitle(tag)
    save(fig, out, '02_detection_stats_%s' % tag, made)


def timing(out, tag, tim, made):
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot([float(r['lift_ms']) for r in tim], lw=0.7, label='lift')
    ax.plot([float(r['track_ms']) for r in tim], lw=0.7, label='track')
    ax.set_ylabel('ms / frame')
    ax.legend()
    ax.set_title('%s timing (detector / depth cached per frame)' % tag)
    save(fig, out, '03_timing_%s' % tag, made)


def hota(out, h, made):
    a = np.arange(0.05, 0.96, 0.05)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    ax2 = axs[1].twinx()
    for c, v in h['classes'].items():
        axs[0].plot(a, v['hota_curve'], '-o', ms=3, color=COL[c], label='%s HOTA %.1f' % (c, 100 * v['HOTA']))
        tp, fp, fn = map(np.array, (v['HOTA_TP'], v['HOTA_FP'], v['HOTA_FN']))
        axs[1].plot(a, tp / np.maximum(1, tp + fp + fn), '-', color=COL[c], label='%s DetA' % c)
        ax2.plot(a, fp, ':', color=COL[c], label='%s FP' % c)
        ax2.plot(a, fn, '--', color=COL[c], label='%s FN' % c)
    axs[0].set_xlabel('alpha (match if 1-d/4m >= alpha)')
    axs[0].set_title('Dev HOTA %.2f  DetA %.3f  AssA %.3f' % (h['score'], h['DetA'], h['AssA']))
    axs[0].legend()
    axs[0].grid(alpha=0.3)
    axs[1].set_ylim(0, 1)
    axs[1].set_ylabel('DetA (solid)')
    ax2.set_ylabel('count per alpha: FP dotted, FN dashed')
    axs[1].set_xlabel('alpha')
    axs[1].set_title('DetA and FP / FN vs alpha')
    h1, l1 = axs[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axs[1].legend(h1 + h2, l1 + l2, fontsize=7, loc='center left')
    axs[1].grid(alpha=0.3)
    save(fig, out, '04_hota_breakdown', made)


def err_range(out, gt, trk, det, poses, made):
    sys.path.insert(0, str(DATASETS['02'] / 'development'))
    import metric
    byf = defaultdict(list)
    for r in trk:
        byf[r['Id']].append(r)
    dbf = defaultdict(list)
    for r in det:
        dbf[r['Id']].append(r)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    for c in COL:
        rr, dd = [], []
        for fid, g in gt.items():
            for o in g['targets']:
                if o['cls'] != c or not metric.in_scope(o['xyz'], g['calibration']):
                    continue
                d = [np.linalg.norm(np.array([float(r['x']), float(r['y']), float(r['z'])]) - o['xyz'])
                     for r in byf.get(fid, []) if r['cls'] == c]
                rr.append(np.hypot(*o['xyz'][:2]))
                dd.append(min(d) if d else 9.0)
        axs[0].scatter(rr, np.minimum(dd, 9), s=4, alpha=0.5, color=COL[c], label=c)
    axs[0].axhline(4, color='k', lw=0.5)
    axs[0].set_xlabel('GT range (m)')
    axs[0].set_ylabel('nearest output distance (m, 9 = none)')
    axs[0].set_title('output centre error vs range')
    axs[0].legend()
    # measurement depth error by cue (nearest measurement to each GT, same class)
    for k, mk in (('zc', 'o'), ('z_ground', 'x'), ('z_height', '+'), ('z_net', '^')):
        rr, ee = [], []
        for fid, g in gt.items():
            T = g['calibration']['T_camera_from_ego']
            T = np.array(T)
            for o in g['targets']:
                zc = (T[:3, :3] @ o['xyz'] + T[:3, 3])[2]
                cand = [(np.linalg.norm(np.array([float(r['x']), float(r['y']), float(r['z'])]) - o['xyz']), r)
                        for r in dbf.get(fid, []) if r['cls'] == o['cls']]
                if not cand:
                    continue
                d, r = min(cand, key=lambda t: t[0])
                if d < 6 and np.isfinite(float(r[k])):
                    rr.append(zc)
                    ee.append(float(r[k]) - zc)
        rr, ee = np.array(rr), np.array(ee)
        bins = np.arange(0, 60, 5)
        med = [np.median(np.abs(ee[(rr >= b) & (rr < b + 5)])) if ((rr >= b) & (rr < b + 5)).sum() > 3 else np.nan
               for b in bins]
        axs[1].plot(bins + 2.5, med, '-' + mk, label=k)
    axs[1].set_xlabel('GT camera depth (m)')
    axs[1].set_ylabel('median |depth error| (m)')
    axs[1].set_title('measurement depth error by cue (fused = zc)')
    axs[1].legend()
    axs[1].grid(alpha=0.3)
    save(fig, out, '05_error_vs_range', made)


def timeline(out, gt, trk, made):
    fig, axs = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    rows = defaultdict(list)
    for fid, g in gt.items():
        f = int(fid.split('_')[1])
        for o in g['targets']:
            rows[o['id']].append((f, 'T'))
        for o in g['ignore']:
            rows[o['id']].append((f, 'I'))
    for i, (k, v) in enumerate(sorted(rows.items())):
        for f, kind in v:
            axs[0].plot([f, f + 1], [i, i], color='green' if kind == 'T' else 'red', lw=4)
    axs[0].set_yticks(range(len(rows)))
    axs[0].set_yticklabels(sorted(rows), fontsize=6)
    axs[0].set_title('GT objects (green TRACK, red IGNORE)')
    tr = defaultdict(list)
    for r in trk:
        tr[(r['track_id'], r['cls'])].append(int(r['Id'].split('_')[1]))
    keys = sorted(tr, key=lambda k: min(tr[k]))
    for i, k in enumerate(keys):
        axs[1].plot(tr[k], [i] * len(tr[k]), '|', color=COL[k[1]], ms=4)
    axs[1].set_yticks(range(len(keys)))
    axs[1].set_yticklabels(['%s %s' % k for k in keys], fontsize=5)
    axs[1].set_title('output tracks')
    axs[1].set_xlabel('frame')
    save(fig, out, '06_track_timeline', made)


def main(run):
    run = Path(run)
    out = run / 'analysis'
    out.mkdir(exist_ok=True)
    made, errors, fan_inputs = [], [], {}
    info = json.loads((run / 'test_info.json').read_text())
    gt = {r['Id']: json.loads(r['Target']) for r in read_csv(DATASETS['02'] / 'development/development_solution.csv')}
    for tag, track, role in (('dev_submission', '02', 'development'), ('submission_1', '01', 'test'),
                             ('submission_2', '02', 'test')):
        if not (run / ('%s_tracks.csv' % tag)).exists():
            continue
        try:
            trk = read_csv(run / ('%s_tracks.csv' % tag))
            det = read_csv(run / ('%s_detections.csv' % tag))
            man = read_csv(run / ('%s_frame_manifest.csv' % tag))
            tim = read_csv(run / ('%s_timings.csv' % tag))
            seqs = sorted({r['sequence'] for r in man})
            for seq in seqs:
                try:
                    from fan_bev import chart
                    ids = [r['Id'] for r in man if r['sequence'] == seq]
                    fig, source = chart(DATASETS[track], role, seq, ids, trk,
                                        gt if role == 'development' else None, track == '01')
                    name = f'07_fan_bev_{tag}_{seq}'
                    save(fig, out, name, made)
                    source['calibration_sha256'] = digest(DATASETS[track] / 'calibration' / (seq + '.json'))
                    fan_inputs[name] = source
                except Exception:
                    errors.append(traceback.format_exc())
            poses = poses_for(track, role, seqs)
            bev(out, tag, trk, poses, gt if role == 'development' else None, made)
            det_stats(out, tag, det, trk, man, made)
            timing(out, tag, tim, made)
            if role == 'development' and info.get('dev_hota'):
                hota(out, info['dev_hota'], made)
                err_range(out, gt, trk, det, poses, made)
                timeline(out, gt, trk, made)
        except Exception:  # noqa: BLE001
            errors.append(traceback.format_exc())
    srcs = {p.name: digest(p) for p in run.glob('*.csv')}
    (out / 'manifest.json').write_text(json.dumps(dict(run=run.name, charts=made, inputs_sha256=srcs,
                                                       fan_inputs=fan_inputs), indent=1))
    (out / 'README.md').write_text('# %s analysis\n\n%s\n\nCharts: %s\n' % (run.name, __doc__, ', '.join(made)))
    if errors:
        (out / 'analysis_status.json').write_text(json.dumps(dict(status='partial', errors=errors), indent=1))
        print('\n'.join(errors))
    print('charts:', len(made), '->', out)


if __name__ == '__main__':
    main(sys.argv[1])
