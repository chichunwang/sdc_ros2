#!/usr/bin/env python3
"""R1：BA 之後的路面沿線 pose graph（接在 F1＋weak 之類的 BA 結果後面，最後一步）。

觀察（outputs/cache/dev100_route_along.py、dev101_near_far.py，F1＋weak `track02_full_2611200139`）：
反向重訪處的路面沿線殘差不是隨機雜訊，而是沿路線成片、同號（frame 1205–1245 約 +0.6～+1.0、1485–1585 約 −0.4～−0.75、
315–495 約 +0.2～+0.8）。只用近處路面（z 2.5–7）和只用遠處（7–14）量到的值幾乎一樣（|殘差| > 0.4 的配對相關 0.97、
斜率 1.2；俯仰誤差造成的假象應該是遠處 ≈ 5 倍），所以是真的沿線位置誤差：去程與回程把同一段路估成不同長度（約 1–2%）。

為什麼放在 BA 之後：路面約束放在 P 階段（P3）時留出配對沿線大幅改善（0.787 → 0.300），但接上 BA（F3、F4）後沒有改善——
BA 裡上百萬個 SIFT 觀測主導沿線分配，三十多條路面邊不是被攤平，就是只對齊被約束的配對、把鄰近的推歪（蹺蹺板）。
這裡把路面量測當最後一步：

  相鄰幀邊      ＝輸入（BA）目前的相對位姿，標準差 ∝ √距離（與 P1／P3 相同的 P1_SIGMAS）→ 保留 BA 的局部形狀
  同方向閉環邊  ＝輸入目前的相對位姿（D8 的閉環幀對）→ 保持現狀
  反向邊        ＝輸入目前的相對位姿，標準差 OPP_SIGMA（俯仰、側傾、橫向、垂直保持現狀；沿線 50＝不約束）
  路面沿線邊    ＝在輸入位姿上量的路面沿線修正（scripts/road_along.py），只約束沿線，σ ra.SIGMA ← 唯一的新資訊

所以除了沿線長度分配，其他關係都盡量維持 BA 的結果。

    python scripts/road_pgo.py --from outputs/run/<BA run>
    交叉驗證：--pairs-from outputs/run/<P 階段的 holdout run> --fold {0,1}
      （配對清單與分塊取自那個 run 的 debug/opposite_registration.csv：第 k 對屬於第 k // 10 塊，fold 對應的塊才加路面邊，
       與 opposite_pgo.py --holdout --holdout-block 10 --holdout-fold 相同；輸出 test run）
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from create_run import create_run, digest  # noqa: E402
import droid_loops as dl  # noqa: E402
import opposite_pgo as op  # noqa: E402
import road_along as ra  # noqa: E402
from run_droid import PGO_SIGMAS  # noqa: E402

VERSION = 'road_pgo-1'
D8 = ROOT / 'outputs/run/track02_full_2611172006'     # LoGeR 高度尺度（loger_height.csv）與同方向閉環幀對的來源
BLOCK = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--from', dest='src', required=True, help='BA 的 run（位姿、相機校正）')
    ap.add_argument('--d8', default=str(D8), help='有 debug/loger_height.csv、loop_measurements.csv 的 D8 run')
    ap.add_argument('--pairs-from', default=None, help='交叉驗證：配對清單與分塊取自這個 holdout run')
    ap.add_argument('--fold', type=int, default=0, choices=[0, 1], help='交叉驗證：哪一半的塊加路面邊')
    a = ap.parse_args()
    src = Path(a.src) if Path(a.src).is_absolute() else ROOT / a.src
    d8 = Path(a.d8) if Path(a.d8).is_absolute() else ROOT / a.d8
    sinfo = json.loads((src / 'test_info.json').read_text())
    track = sinfo['track']
    data = ROOT / ('data/data_VSLAM-T%d/Track%d/data' % (int(track), int(track)))
    result_name = 'result_%d.csv' % int(track)
    ts, T = op.load_poses(src / result_name)
    cal = (sinfo.get('summary', {}).get('bundle') or {}).get('calibration') or json.loads((d8 / 'test_info.json').read_text())['parameters']['calibration']
    ci = json.loads((data / 'camera_info.json').read_text())
    K0 = np.array([[ci['fx'], 0, ci['cx']], [0, ci['fy'], ci['cy']], [0, 0, 1.0]])
    K = K0.copy(); K[0, 2], K[1, 2] = cal['cx'], cal['cy']
    op.Ctx.K0, op.Ctx.Kc, op.Ctx.dist = K0, K, np.array([cal['k1'], cal['k2'], 0, 0, 0.0])
    op.Ctx.data, op.Ctx.ts, op.Ctx.T, op.Ctx.unit = data, ts, T, 1.0
    op.Ctx.hs = np.array([float(r['depth_scale']) for r in csv.DictReader(open(d8 / 'debug' / 'loger_height.csv'))])
    up = -T[:, :3, 1].mean(0); up /= np.linalg.norm(up)
    ra.Ctx.T, ra.Ctx.ts, ra.Ctx.data, ra.Ctx.Kc, ra.Ctx.dist = T, ts, data, op.Ctx.Kc, op.Ctx.dist
    ra.Ctx.cloud, ra.Ctx.approach, ra.Ctx.up = op._cloud, op.APPROACH, up

    holdout = a.pairs_from is not None
    if holdout:
        pf = Path(a.pairs_from) if Path(a.pairs_from).is_absolute() else ROOT / a.pairs_from
        pairs = [(int(r['frame_a']), int(r['frame_b'])) for r in csv.DictReader(open(pf / 'debug' / 'opposite_registration.csv'))]
    else:
        pairs, _ = op.opposite_pairs(T)
    run = create_run('test' if holdout else 'full', '%02d' % int(track))
    info = json.loads((run / 'test_info.json').read_text())
    t0 = time.time()

    # ---- 保持現狀的邊：同方向閉環（D8 的幀對）、反向配對（沿線不約束）
    same = []
    for r in csv.DictReader(open(d8 / 'debug' / 'loop_measurements.csv')):
        if r['reason'] == 'ok':
            i, j = int(r['frame_a']), int(r['frame_b'])
            same.append((i, j, dl.inv(T[i]) @ T[j]))
    keep_opp = [(i, j, dl.inv(T[i]) @ T[j], op.OPP_SIGMA) for i, j in pairs]

    # ---- 路面沿線量測（輸入位姿上）
    with Pool(12) as pool:
        ms = pool.map(ra.measure, pairs, chunksize=1)
    t1 = time.time()
    road, rows = [], []
    sigma = [1e3] * 5 + [ra.SIGMA]
    for k, ((i, j), m) in enumerate(zip(pairs, ms)):
        ok = m is not None and m['accepted']
        use = ok and (not holdout or (k // BLOCK) % 2 == a.fold)
        rows.append(dict(frame_a=i, frame_b=j, road_along=m['along'] if m else '', road_peak=m['peak'] if m else '',
                         road_second=m['second'] if m else '', road_accepted=int(ok), road_used=int(use)))
        if use:
            f = T[j, :3, 2] - (T[j, :3, 2] @ up) * up
            Tw = np.eye(4); Tw[:3, 3] = m['along'] * f / np.linalg.norm(f)    # b 沿它的水平前進方向搬 along
            road.append((i, j, dl.inv(T[i]) @ Tw @ T[j], sigma))
    print('road-along: %d pairs, %d confident, %d used as edges' % (len(pairs), sum(r['road_accepted'] for r in rows), len(road)), flush=True)

    # ---- pose graph：相鄰幀（輸入的相對位姿）＋保持現狀的閉環／反向邊＋路面沿線邊
    T2, pg = dl.pose_graph(T, same + keep_opp + road, **op.P1_SIGMAS, max_nfev=300)
    t2 = time.time()
    (run / 'debug').mkdir(exist_ok=True)
    with open(run / 'debug' / 'road_edges.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0].keys()) if rows else ['frame_a'])
        w.writeheader(); w.writerows(rows)
    with open(run / result_name, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['timestamp'] + ['m%d%d' % (i, j) for i in range(4) for j in range(4)])
        for name, M in zip(ts, T2):
            w.writerow([name] + ['%.10g' % v for v in M.ravel()])
    with open(run / 'frame_manifest.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['idx', 'timestamp_ns', 'image', 'ply'])
        for i, name in enumerate(ts):
            w.writerow([i, name, 'images/%s.jpg' % name, 'raw_ply/%s.ply' % name])
    chk = subprocess.run([sys.executable, str(ROOT / 'scripts/check_submission.py'), str(run / result_name),
                          str(data / 'sample_submission.csv')], capture_output=True, text=True)
    moved = np.linalg.norm(T2[:, :3, 3] - T[:, :3, 3], axis=1)
    info.update(
        status='success' if chk.returncode == 0 else 'failed',
        experiment='R1_road_pgo_after_ba' + (('_holdout' + ('_fold1' if a.fold else '')) if holdout else ''),
        version=VERSION, frame_count=len(ts),
        parameters=dict(source_run=str(src.relative_to(ROOT)), source_result_sha256=digest(src / result_name),
                        d8_run=str(d8.relative_to(ROOT)), calibration=cal, pgo_sigmas=op.P1_SIGMAS, opposite_keep_sigma=op.OPP_SIGMA,
                        same_loop_sigma=[PGO_SIGMAS['loop_sigma_rot'], PGO_SIGMAS['loop_sigma_trans']],
                        road_along=dict(version=ra.VERSION, sigma=ra.SIGMA, min_peak=ra.MIN_PEAK, max_second_ratio=ra.MAX_SECOND_RATIO,
                                        max_correction=ra.MAX_CORRECTION),
                        holdout=dict(pairs_from=str(pf.relative_to(ROOT)), block=BLOCK, fold=a.fold) if holdout else None),
        timings_seconds=dict(road_measure=t1 - t0, pose_graph=t2 - t1),
        summary=dict(opposite_pairs=len(pairs), road_confident=sum(r['road_accepted'] for r in rows), road_used=len(road),
                     same_direction_loops=len(same), pose_graph=pg,
                     moved=dict(median=float(np.median(moved)), p95=float(np.percentile(moved, 95)), max=float(moved.max()))),
        check_submission=chk.stdout.strip())
    (run / 'test_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2, default=float) + '\n', encoding='utf-8')
    print('run: %s' % run)
    print('moved median %.3f p95 %.3f max %.3f' % (np.median(moved), np.percentile(moved, 95), moved.max()))
    print('submission check:', chk.stdout.strip())
    if info['status'] == 'success' and not holdout:   # read-only charts in <run>/analysis (same as droid_ba / opposite_pgo)
        subprocess.run([sys.executable, str(ROOT / 'scripts/analyze_external_run.py'), str(run)])


if __name__ == '__main__':
    main()
