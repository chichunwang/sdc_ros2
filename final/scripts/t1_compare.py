#!/usr/bin/env python3
"""Offline paired diagnostics for Track01 runs with the same IDs. Never used by inference.

  python scripts/t1_compare.py <10f run> <10g run> <10h run> <10f trace directory>

The last run receives plots 07 and 08, the paired data and a manifest in analysis/.
Use scripts/t1_trace.py --variant t1_10f for the box-to-ID assignments. Interpolation
uses neighbouring observations for diagnosis ONLY and never creates a submission.
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from create_run import digest  # noqa: E402
from mot.dataset import DATASETS, iter_frames  # noqa: E402
from mot.geometry import project  # noqa: E402

COLORS = ['#ad4c2c', '#5379bd', '#00776e']
NAMES = ['10f', '10g', '10h']
INK = '#152c41'


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def load_run(run):
    info = json.loads((run / 'test_info.json').read_text())
    if (info['track'] != '01' or info['status'] != 'done' or info['test_stats']['validator_rc']
            or digest(run / 'submission_1.csv') != info['submission_sha256']):
        raise ValueError(f'Invalid Track01 run: {run}')
    data = {}
    for r in rows(run / 'submission_1_tracks.csv'):
        key = (r['Id'], r['track_id'], r['cls'])
        if key in data:
            raise ValueError(f'Duplicate output: {key}')
        data[key] = [float(r[c]) for c in 'xyz']
    return data


def paired_metrics(runs, trace):
    frames = {f.id: f for f in iter_frames(DATASETS['01'], 'test')}
    data = [load_run(run) for run in runs]
    if not all(d.keys() == data[0].keys() for d in data[1:]):
        raise ValueError('Different frame, ID or class sets. A paired comparison would be misleading.')
    tr = {(r['Id'], r['out_id'], r['cls']): r for r in rows(trace / 'trace.csv') if r['output'] == '1'}
    if tr.keys() != data[0].keys():
        raise ValueError('The diagnostic trace does not match the baseline.')
    by = defaultdict(list)
    for fid, tid, cls in data[0]:
        by[(frames[fid].seq, tid, cls)].append(fid)
    pairs, jitter, tracks = [], [], {}
    for (seq, tid, cls), ids in by.items():
        f = [frames[i] for i in ids]
        cal = f[0].calib
        idx = np.array([a.index for a in f])
        ts = np.array([a.timestamp_ns for a in f], dtype=np.int64)
        tc = np.array([a.camera_timestamp_ns for a in f], dtype=np.int64)
        xyz = np.array([[d[i, tid, cls] for i in ids] for d in data])
        uv, z = project(cal.K, cal.T_cam_ego, xyz.reshape(-1, 3), cal.D)
        u = uv[:, 0].reshape(len(data), -1)
        z = z.reshape(len(data), -1)
        box = np.array([[float(tr[i, tid, cls][k]) for k in ('x1', 'x2')] for i in ids])
        centre = box.mean(axis=1)
        depth = np.linalg.norm(xyz[:, :, :2], axis=2)
        tracks[seq, tid] = (idx, z, u, tc, ts, centre)
        for j in range(1, len(ids) - 1):
            if idx[j + 1] - idx[j - 1] != 2:
                continue  # no bridging of gaps or switches for the jitter metric
            radial = depth[:, j - 1] - 2 * depth[:, j] + depth[:, j + 1]
            jitter.append((seq, tid, cls, idx[j], *radial))
            # Leave out the current exposure, including every duplicate. Match release time
            # against the two closest distinct observations bracketing it, never extrapolate.
            a, b = j - 1, j + 1
            while a >= 0 and tc[a] == tc[j]:
                a -= 1
            while b < len(f) and tc[b] == tc[j]:
                b += 1
            if a < 0 or b >= len(f) or idx[b] - idx[a] != b - a:
                continue
            if tc[a] >= ts[j] or tc[b] <= ts[j] or tc[b] - tc[a] > 400_000_000:
                continue
            if box[a:b+1, 0].min() <= 3 or box[a:b+1, 1].max() >= cal.width - 3:
                continue
            speed = (centre[b] - centre[a]) / ((tc[b] - tc[a]) * 1e-9)
            # Apply the same mask and scale to all variants, using baseline camera depth.
            if abs(speed) * z[0, j] / cal.K[0, 0] < 2.:
                continue
            ref = centre[a] + speed * ((ts[j] - tc[a]) * 1e-9)
            residual = (u[:, j] - ref) * np.sign(speed)
            pairs.append((seq, tid, cls, idx[j], (ts[j] - tc[j]) * 1e-6, ref, *residual))
    return pairs, jitter, tracks


def setup():
    font = os.environ.get('MOT_CJK_FONT')
    if font:
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.edgecolor': '#cfdae0', 'axes.axisbelow': True,
                         'axes.titlelocation': 'left', 'axes.titlepad': 12, 'axes.titlesize': 14,
                         'xtick.color': '#4a6071', 'ytick.color': '#4a6071', 'axes.labelcolor': '#4a6071',
                         'text.color': INK, 'font.size': 11, 'axes.unicode_minus': False, 'pdf.fonttype': 42})
    return bool(font)


def save(fig, out, name):
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{name}.{ext}', dpi=150, facecolor='white')
    plt.close(fig)


def render(out, pairs, jitter, tracks, zh):
    def t(cn, en):
        return cn if zh else en

    def figure(title, subtitle):
        fig, ax = plt.subplots(2, 2, figsize=(13.8, 8.5))
        fig.subplots_adjust(left=.082, right=.97, top=.806, bottom=.12, hspace=.64, wspace=.24)
        fig.text(.05, .94, title, fontsize=21)
        fig.text(.05, .895, subtitle, fontsize=12, color='#4a6071')
        for a in ax.flat:
            a.grid(axis='y', color='#e5ecee')
            a.tick_params(length=0, pad=7)
        return fig, ax

    fig, ax = figure(t('拍攝時間與深度權重如何影響追蹤位置', 'Tracking at release time with irregular image captures'),
                     t('同一組物件和幀逐筆比較。上排看水平方向的投影差距，下排看距離隨時間的跳動。',
                       'Identical frame and object IDs. Top: horizontal reprojection. Bottom: radial second differences.'))
    stats = {}
    for i, seq in enumerate(('S01', 'S02')):
        err = np.abs(np.array([r[-3:] for r in pairs if r[0] == seq]))
        med, p90 = np.percentile(err, [50, 90], axis=0)
        a = ax[0, i]
        for j, (name, color) in enumerate(zip(NAMES, COLORS)):
            a.plot(np.sort(err[:, j]), np.arange(1, len(err) + 1) * 100 / len(err), color=color,
                   label=f'{name}    {med[j]:.1f} / {p90[j]:.1f} px', lw=2.3, ls=['-', '--', '-'][j])
        a.set(xlim=(0, np.ceil(p90.max() * 1.55)), ylim=(0, 101),
              xlabel=t('與相鄰影像內插位置的距離（像素）', 'Absolute residual to interpolated box centre (px)'),
              ylabel=t('累積比例（%）', 'Cumulative share (%)'))
        a.set_title(seq + t(f'  投影差距越小越好  ·  {len(err)} 筆', f'  Reprojection residual  ·  n = {len(err)}'))
        a.legend(loc='lower right', frameon=False, title=t('中位數 / 第 90 百分位', 'Median / 90th percentile'), fontsize=10)
        stats[seq] = dict(n=len(err), median_px=med.tolist(), p90_px=p90.tolist())
        cls = ['Car', 'Scooter'][i]
        rad = np.array([r[-3:] for r in jitter if r[2] == cls])
        rms = np.sqrt(np.mean(rad ** 2, axis=0))
        stats[cls] = dict(n=len(rad), radial_rms_m=rms.tolist(), p90_m=np.percentile(abs(rad), 90, axis=0).tolist())
        a = ax[1, i]
        a.set_title(t(['汽車', '機車'][i] + f'  距離抖動  ·  {len(rad)} 組連續三幀', f'{cls}  Range jitter  ·  {len(rad)} triplets'))
        a.barh(NAMES, rms, height=.5, color=COLORS)
        a.invert_yaxis()
        a.set_xlim(0, rms.max() * 1.25)
        a.set_xlabel(t('與自車距離的二階差分均方根（公尺）', 'RMS second difference of range (m)'))
        for j, val in enumerate(rms):
            a.text(val + .01, j, f'{val:.3f} m', va='center')
    fig.text(.05, .031, t('僅供事後診斷。相鄰框中心與平順程度無法證明 3D 精度，Track01 沒有公開真值。',
                         'Diagnostic only. Neither image interpolation nor smoothness establishes 3D accuracy. Track01 has no public GT.'),
             color='#52697b', fontsize=10)
    save(fig, out, '07_time_and_depth')
    fig, ax = figure(t('從同一台車看時間與深度的影響', 'Timing and depth effects on individual tracks'),
                     t('上排為影像橫向位置與拍攝時差，下排為輸出中心沿相機光軸的深度。虛線處可在 RViz 慢速重播。',
                       'Top: horizontal motion and capture lag. Bottom: camera depth. Replay the dashed frames in RViz.'))
    # Selected diagnostic examples for the original 10f associations. No IDs are used during prediction.
    idx, z, u, tc, ts, centre = tracks['S01', '28']
    a = ax[0, 0]
    for j in range(3):
        a.plot(idx, u[j], color=COLORS[j], lw=1.6, ls=['-', '--', '-'][j], label=NAMES[j])
    a.scatter(idx + (tc - ts) * 1e-8, centre, s=10, color=INK, zorder=4,
              label=t('原始框（拍攝時刻）', 'Observed at capture time'))
    a.set_title(t('S01  汽車 #28  穿越路口', 'S01  Car #28 crossing'))
    a.set_ylabel(t('水平位置（像素）', 'Column (px)'))
    a.legend(loc='best', frameon=False, fontsize=9)
    a = ax[0, 1]
    a.axhline(0, color=INK, lw=.8)
    a.bar(idx, (ts - tc) * 1e-6, color=np.where(ts >= tc, '#3b7484', '#c06b43'))
    a.set_title(t('同一段的拍攝時差，負值代表影像較晚', 'Same interval: negative means late capture'))
    a.set_ylabel(t('幀時間減拍攝時間（毫秒）', 'Release minus capture (ms)'))
    for i, (seq, tid, frame) in enumerate((('S01', '39', 429), ('S02', '15', 164))):
        idx, z, *_ = tracks[seq, tid]
        a = ax[1, i]
        a.axvline(frame, color='#71808d', lw=1, ls='--')
        for j in range(3):
            x, y = idx.astype(float), z[j].copy()
            # Explicit line breaks: no invented samples through a detection gap.
            cut = np.where(np.diff(x) > 1)[0] + 1
            a.plot(np.insert(x, cut, np.nan), np.insert(y, cut, np.nan), '.-', color=COLORS[j], lw=1.6, label=NAMES[j])
        lo, hi = max(idx.min(), frame - 8), min(idx.max(), frame + 13)
        shown = z[:, (idx >= lo) & (idx <= hi)]
        pad = max(.5, np.ptp(shown) * .15)
        a.set(xlim=(lo - .4, hi + .4), ylim=(shown.min() - pad, shown.max() + pad))
        a.set_title(t(['S01  機車 #39  第 429 幀深度突變', 'S02  汽車 #15  第 164 幀通過電線桿'][i],
                      ['S01  Scooter #39  ·  Depth jump at frame 429', 'S02  Car #15  ·  Passing a pole at frame 164'][i]))
        a.set_ylabel(t('相機深度（公尺）', 'Camera depth (m)'))
        a.legend(loc='best', ncol=3, frameon=False, fontsize=9)
    for a in ax.flat:
        a.set_xlabel(t('序列幀號', 'Frame index'))
        a.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    fig.text(.05, .031, t('10f 為已評分版本。10g 按每次拍攝時間更新，10h 再降低深度線索互相矛盾時的量測權重。',
                         '10f: scored reference. 10g: exposure timing. 10h: exposure timing and adaptive depth uncertainty.'),
             color='#52697b', fontsize=10)
    save(fig, out, '08_track_examples')
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', nargs=3, type=Path)
    p.add_argument('trace', type=Path)
    a = p.parse_args()
    out = a.runs[-1] / 'analysis'
    out.mkdir(exist_ok=True)
    pairs, jitter, tracks = paired_metrics(a.runs, a.trace)
    stats = render(out, pairs, jitter, tracks, setup())
    for label, table, cols in [('bearing', pairs, ['lag_ms', 'interpolated_u_px']),
                               ('radial', jitter, [])]:
        with (out / f'{label}_pairs.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['seq', 'id', 'cls', 'frame', *cols, *NAMES])
            w.writerows(table)
    inputs = [d / ('submission_1' + s + '.csv') for d in a.runs for s in ('', '_tracks')]
    inputs += [a.trace / 'trace.csv', Path(__file__).resolve(), DATASETS['01'] / 'frames.csv']
    inputs += [DATASETS['01'] / folder / f'{seq}.json' for folder in ('calibration', 'ego_pose')
               for seq in ('S01', 'S02')]
    manifest = dict(runs=dict(zip(NAMES, [d.name for d in a.runs])), metrics=stats,
                    inputs_sha256={str(f.resolve().relative_to(ROOT)): digest(f) for f in inputs})
    (out / 'comparison.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
