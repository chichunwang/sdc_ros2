#!/usr/bin/env python3
"""C1：分量融合——沿線取一個版本、橫向與垂直取另一個版本。

為什麼：雙向交叉驗證（outputs/cache/dev91_cv2.py，留出 158 對）顯示兩個版本各有強項，而且來自不同的量測：
  F1＋weak（`--weak-odom`）              沿線最好（路面量測）
  ×0.03＋weak（反向邊 σ ×0.03＋weak）   橫向 −0.044、垂直 −0.029，兩者都顯著（GICP 量測，與路面量測無關），沿線較差
×0.03 把反向邊的俯仰、側傾、橫向、垂直一起綁緊：橫向、垂直變好是約束本身的效果；沿線變差是副作用（彎道上橫向牽動沿線）。
所以逐幀把兩條軌跡的差拆開，只收下「橫向＋垂直」那部分，沿線維持 F1＋weak。

做法：
  1. other 以全域 Sim(3)（Umeyama，位置）對齊到 base。
  2. 每幀的差 d = X_other − X_base，用 base 的局部座標拆開：f＝相機前方投到水平面（沿線）、u＝上（所有幀相機 −y 的平均）、
     l＝u × f（橫向）。
  3. X_new = X_base + (d·l) l + (d·u) u；旋轉沿用 base（評分只看位置，旋轉只需合法）。

    python scripts/component_fuse.py --base outputs/run/<F1weak> --lat-vert outputs/run/<x0.03 weak> [--test]
--test 產生 test run（交叉驗證用）。
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from create_run import create_run, digest  # noqa: E402
from lap_consistency import umeyama  # noqa: E402

VERSION = 'component_fuse-1'


def load(fn):
    rows = list(csv.reader(open(fn)))[1:]
    return [r[0] for r in rows], np.array([[float(x) for x in r[1:]] for r in rows]).reshape(-1, 4, 4)


def fuse(A, B):
    """A：沿線來源（base），B：橫向／垂直來源。回傳 (融合後位姿, 分量差 dict)。"""
    pa = A[:, :3, 3]
    s, R, t = umeyama(B[:, :3, 3], pa)
    pb = s * B[:, :3, 3] @ R.T + t
    up = -A[:, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    f = A[:, :3, 2] - np.outer(A[:, :3, 2] @ up, up)
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    lat = np.cross(up, f)
    d = pb - pa
    dl, du, df = np.einsum('ij,ij->i', d, lat), d @ up, np.einsum('ij,ij->i', d, f)
    out = A.copy()
    out[:, :3, 3] = pa + dl[:, None] * lat + du[:, None] * up
    return out, dict(lateral=dl, vertical=du, along_dropped=df, sim3_scale=float(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True, help='沿線來源（例如 F1＋weak）')
    ap.add_argument('--lat-vert', required=True, help='橫向、垂直來源（例如 ×0.03＋weak）')
    ap.add_argument('--test', action='store_true', help='產生 test run（交叉驗證用）')
    a = ap.parse_args()
    base = Path(a.base) if Path(a.base).is_absolute() else ROOT / a.base
    other = Path(a.lat_vert) if Path(a.lat_vert).is_absolute() else ROOT / a.lat_vert
    binfo = json.loads((base / 'test_info.json').read_text())
    track = '%02d' % int(binfo['track'])
    name = 'result_%d.csv' % int(track)
    ta, A = load(base / name)
    tb, B = load(other / name)
    if ta != tb:
        raise SystemExit('timestamp 不一致')
    F, comp = fuse(A, B)
    run = create_run('test' if a.test else 'full', track)
    with open(run / name, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['timestamp'] + ['m%d%d' % (i, j) for i in range(4) for j in range(4)])
        for tsn, T in zip(ta, F):
            w.writerow([tsn] + ['%.10g' % v for v in T.ravel()])
    with open(run / 'frame_manifest.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['idx', 'timestamp_ns', 'image', 'ply'])
        for i, tsn in enumerate(ta):
            w.writerow([i, tsn, 'images/%s.jpg' % tsn, 'raw_ply/%s.ply' % tsn])
    data = ROOT / ('data/data_VSLAM-T%d/Track%d/data' % (int(track), int(track)))
    chk = subprocess.run([sys.executable, str(ROOT / 'scripts/check_submission.py'), str(run / name),
                          str(data / 'sample_submission.csv')], capture_output=True, text=True)
    info = json.loads((run / 'test_info.json').read_text())
    p95 = {k: float(np.percentile(np.abs(v), 95)) for k, v in comp.items() if k != 'sim3_scale'}
    info.update(status='success' if chk.returncode == 0 else 'failed', version=VERSION, experiment='C1_component_fuse',
                frame_count=len(ta),
                parameters=dict(base=str(base.relative_to(ROOT)), lat_vert=str(other.relative_to(ROOT)),
                                base_sha256=digest(base / name), lat_vert_sha256=digest(other / name),
                                method='Sim(3)-align lat_vert to base; per frame keep lateral+vertical of the difference '
                                       '(base horizontal heading frame), drop along; rotations from base'),
                # 相機校正沿用 base（下游的路面／GICP 檢查會讀這裡）
                summary=dict(bundle=dict(calibration=(binfo.get('summary', {}).get('bundle') or {}).get('calibration')),
                             sim3_scale=comp['sim3_scale'], abs_p95=p95),
                submission=dict(check_returncode=chk.returncode, check_output=chk.stdout[-1000:] + chk.stderr[-1000:]))
    (run / 'test_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n')
    if info['status'] == 'success' and not a.test:
        subprocess.run([sys.executable, str(ROOT / 'scripts/analyze_external_run.py'), str(run)])
    print('run:', run)
    print('abs p95 of the difference:', json.dumps({k: round(v, 3) for k, v in p95.items()}))
    print('submission check:', chk.stdout.strip())


if __name__ == '__main__':
    main()
