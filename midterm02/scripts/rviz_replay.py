#!/usr/bin/env python3
"""把跑完的 run（DROID／P1／F1／任何有 result_*.csv 的 run）重播到 RViz，方便除錯。

只有 gslam（E 系列）在執行中會串流到 RViz；DROID、P1、F1 是另外的程式，跑的時候沒有畫面。
這個工具在 run 結束後，依它的位姿逐幀送出：相機影像、該幀的 LoGeR 點雲、累積的點雲地圖、軌跡，
以及閉環／反向重訪配對（綠線，取自 run 或它來源的 debug/edges.npz）。另一條路徑（/vslam/path_odometry）
畫對照 run（預設是 Track2 目前最佳 F1），先 Sim(3) 對齊到這個 run。只讀取檔案，不改任何結果。

    ./scripts/dev.sh replay outputs/run/<run> [--ref outputs/run/<對照 run>] [--step 2] [--fps 8] [--start 1550 --end 1750]
    [--mast3r outputs/run/<MASt3R match run>]   # 特徵面板改成「去程｜回程」並排與跨趟匹配；影像文字加上和對照 run 的差（公尺）

點雲尺度：Track2 的 DROID 系列單位＝相機高度正規化的 LoGeR，所以每幀點雲乘 D8 的 depth_scale，
再乘「這個 run 的路長 ÷ D8 路長」；其他情況只乘路長比（以對照 run 為準），只影響顯示。
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'vslam'))
from lap_consistency import umeyama  # noqa: E402

DEFAULT_REF = {'02': 'outputs/run/track02_full_2611172344', '01': 'outputs/run/track01_full_2611161954'}
HEIGHT_FROM = {'02': 'outputs/run/track02_full_2611172006'}   # 有 debug/loger_height.csv 的 D8


def load(fn):
    rows = list(csv.reader(open(fn)))[1:]
    return [r[0] for r in rows], np.array([[float(x) for x in r[1:]] for r in rows]).reshape(-1, 4, 4)


def path_len(T):
    return float(np.sum(np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1)))


def find_edges(run, name='edges.npz'):
    """run 自己或來源鏈（parameters.source_run）上的第一個 debug/<name>。"""
    for _ in range(6):
        if (run / 'debug' / name).exists():
            return run / 'debug' / name
        src = json.loads((run / 'test_info.json').read_text()).get('parameters', {}).get('source_run')
        if not src:
            return None
        run = ROOT / src
    return None


class PairView:
    """MASt3R 相向配對的「去程 a｜回程 b」並排影像（去畸變），畫出信心 > conf 的跨趟匹配，附上該配對的量測。"""

    def __init__(self, match_run, measure_csv, ds, conf):
        import pickle
        with open(match_run / 'debug' / 'opp_mast3r_tracks.pkl', 'rb') as fh:
            tr = pickle.load(fh)
        self.K, self.dist = np.array(tr['meta']['K']), np.array(tr['meta']['dist'])
        self.hood = tr['meta'].get('hood_row')
        self.pairs = sorted(tr['pairs'], key=lambda p: p['a'])
        self.a = np.array([p['a'] for p in self.pairs])
        self.meas = {}
        if measure_csv is not None:
            for r in csv.DictReader(open(measure_csv)):
                self.meas[(int(r['a']), int(r['b']))] = r
        self.ds, self.conf, self.cache = ds, conf, {}

    def latest(self, i, a0):
        """frame i 之前（含）最近的一個配對的並排影像；沒有則 None。"""
        k = np.searchsorted(self.a, i, side='right') - 1
        if k < 0 or self.a[k] < a0:
            return None
        if k not in self.cache:
            self.cache = {k: self.render(self.pairs[k])}
        return self.cache[k]

    def render(self, p):
        import cv2
        a, b = p['a'], p['b']
        ims = [cv2.undistort(self.ds.load_image(f), self.K, self.dist, None, self.K) for f in (a, b)]
        h, w = ims[0].shape[:2]
        out = np.hstack([cv2.resize(x, None, fx=0.5, fy=0.5) for x in ims])
        m = p['conf'][a] > self.conf
        pa, pb, cf = p['obs'][a][m] / 2, p['obs'][b][m] / 2, p['conf'][a][m]
        for k in range(0, len(pa), max(1, len(pa) // 250)):
            c = (0, 220, 0) if cf[k] > 3 else ((0, 220, 220) if cf[k] > 2 else (0, 140, 255))
            x0, x1 = (int(pa[k, 0]), int(pa[k, 1])), (int(pb[k, 0] + w / 2), int(pb[k, 1]))
            cv2.line(out, x0, x1, c, 1, cv2.LINE_AA)
            cv2.circle(out, x0, 2, c, -1)
            cv2.circle(out, x1, 2, c, -1)
        if self.hood:
            cv2.line(out, (0, int(self.hood / 2)), (out.shape[1], int(self.hood / 2)), (0, 0, 255), 1)
        r = self.meas.get((a, b), {})
        g = lambda key: ('%+.2f' % float(r[key])) if r.get(key) not in (None, '') else '-'
        lines = ['MASt3R facing pair  a=%d (outbound, left) | b=%d (return, right)' % (a, b),
                 'cross matches conf>%.1f: %d   (green >3, yellow >2, orange >%.1f)' % (self.conf, int(m.sum()), self.conf),
                 'measured on source P1: along %s  lateral %s  vertical %s m  yaw %s deg' % (g('along'), g('lateral'), g('vertical'), g('yaw_deg')),
                 'npts %s  med_px_b %s  accepted %s  used %s' % (r.get('npts', '-'), r.get('med_px_b', '-')[:4], r.get('accepted', '-'), r.get('used', '-'))]
        for n, text in enumerate(lines):
            cv2.putText(out, text, (8, 24 + 24 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(out, text, (8, 24 + 24 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        return out


def main():
    from gslam.dataset import Dataset
    from gslam.viz_stream import VizStream
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--ref', default=None, help='對照 run（畫成另一條路徑）；預設依 Track 取目前最佳')
    ap.add_argument('--step', type=int, default=2, help='每幾幀送一次畫面')
    ap.add_argument('--kf-every', type=int, default=10, help='每幾幀加一份點雲進地圖')
    ap.add_argument('--fps', type=float, default=30.0, help='重播速度（畫面幀／秒；0＝盡快）')
    ap.add_argument('--rviz', default='rviz:5600')
    ap.add_argument('--note', action='append', help='影像上多加一行說明（可重複）')
    ap.add_argument('--start', type=int, default=0, help='只播這一段（frame，含）')
    ap.add_argument('--end', type=int, default=None, help='只播到這一幀（不含）；預設到最後')
    ap.add_argument('--mast3r', default=None, help='MASt3R 相向配對的 match run（有 debug/opp_mast3r_tracks.pkl）：'
                                                   '特徵影像改成「去程｜回程」並排與跨趟匹配')
    ap.add_argument('--mast3r-conf', type=float, default=1.5)
    ap.add_argument('--route-m', type=float, default=2100.0, help='顯示和對照 run 的差時，把路長換成公尺（Track2 約 2.1 km）')
    a = ap.parse_args()
    run = (ROOT / a.run) if not Path(a.run).is_absolute() else Path(a.run)
    info = json.loads((run / 'test_info.json').read_text())
    track = '%02d' % int(info['track'])
    data = ROOT / ('data/data_VSLAM-T%d/Track%d/data' % (int(track), int(track)))
    ts, T = load(sorted(run.glob('result_*.csv'))[0])
    ds = Dataset(data)
    if list(ds.timestamps) != list(ts):
        raise SystemExit('run 的 timestamp 與資料不一致')

    a0, a1 = max(a.start, 0), min(a.end or len(T), len(T))
    ref_path = ROOT / (a.ref or DEFAULT_REF.get(track, ''))
    R_ref = None
    if a.ref or track in DEFAULT_REF:
        _, Tr = load(sorted(ref_path.glob('result_*.csv'))[0])
        s, R, t = umeyama(Tr[a0:a1, :3, 3], T[a0:a1, :3, 3])   # 只播一段時，只用這段對齊（看局部形狀差）
        R_ref = Tr.copy()
        R_ref[:, :3, :3] = R @ Tr[:, :3, :3]
        R_ref[:, :3, 3] = s * Tr[:, :3, 3] @ R.T + t

    if a0 > 0 or a1 < len(T):
        # 只播一段：顯示座標平移到這段起點（RViz 預設視角看原點附近），只影響顯示
        o = T[a0, :3, 3].copy()
        T = T.copy()
        T[:, :3, 3] -= o
        if R_ref is not None:
            R_ref[:, :3, 3] -= o
    hs = np.ones(len(T))
    g = 1.0
    if track in HEIGHT_FROM:
        hsrc = ROOT / HEIGHT_FROM[track]
        hs = np.array([float(r['depth_scale']) for r in csv.DictReader(open(hsrc / 'debug' / 'loger_height.csv'))])
        g = path_len(T) / path_len(load(sorted(hsrc.glob('result_*.csv'))[0])[1])
    elif R_ref is not None:
        g = 1.0
    E = None
    ef = find_edges(run)
    if ef is not None:
        E = dict(np.load(ef))
    pairs = np.zeros((0, 2), dtype=np.int64)
    if E is not None:
        pairs = np.concatenate([E['same_ij'], E['opp_ij']]).astype(np.int64)
        pairs = pairs[(pairs.min(1) >= a0) & (pairs.max(1) < a1)]

    pv = None
    if a.mast3r:
        mrun = (ROOT / a.mast3r) if not Path(a.mast3r).is_absolute() else Path(a.mast3r)
        pv = PairView(mrun, find_edges(run, 'opp_mast3r_measure.csv'), ds, a.mast3r_conf)
    # 和對照 run 的差（公尺，這個 run 的前進／左／上方向），只用於文字
    m_per_unit = a.route_m / max(path_len(T), 1e-9)
    fwd = np.gradient(T[:, :3, 3], axis=0)
    fwd /= np.maximum(np.linalg.norm(fwd, axis=1, keepdims=True), 1e-9)
    upv = -T[:, :3, 1]
    upv -= (upv * fwd).sum(1, keepdims=True) * fwd
    upv /= np.linalg.norm(upv, axis=1, keepdims=True)
    left = np.cross(upv, fwd)

    viz = VizStream(a.rviz, ds.K, (ds.camera_info['width'], ds.camera_info['height']))
    vcfg = dict(max_depth_m=15.0, frame_point_step=2, keyframe_point_step=6)
    kf_idx = list(range(a0, a1, a.kf_every))
    print('重播 %s（%s，%d 幀，每 %d 幀一張畫面）；對照 %s；配對 %d（%s）' % (
        run.name, info.get('experiment'), len(T), a.step, ref_path.name if R_ref is not None else '無', len(pairs),
        ef.relative_to(ROOT) if ef is not None else '無'), flush=True)
    t_last = time.time()
    sent_kf = 0
    for i in range(a0, a1, a.step):
        xyz, rgb = ds.load_cloud(i)
        img = ds.load_image(i)
        sc = hs[i] * g
        vx, vc = viz.color_cloud(xyz, rgb, vcfg['max_depth_m'], vcfg['frame_point_step'])
        lines = ['%s  %s' % (run.name, info.get('experiment')), 'frame %d / %d' % (i, len(T) - 1)] + (a.note or [])
        if R_ref is not None:
            d = (R_ref[i, :3, 3] - T[i, :3, 3]) * m_per_unit
            lines.append('ref - this [m]: fwd %+.2f  left %+.2f  up %+.2f' % (d @ fwd[i], d @ left[i], d @ upv[i]))
        ann = VizStream.annotate(img, None, None, None, None, lines) if img is not None else None
        if pv is not None:
            pimg = pv.latest(i, a0)
            if pimg is not None:
                ann = pimg.copy()
                for n, text in enumerate(lines[1:][::-1]):
                    y = ann.shape[0] - 12 - 24 * n
                    cv2.putText(ann, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(ann, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        viz.frame(dict(idx=i, tracking_status='replay'), T[i], R_ref[i] if R_ref is not None else T[i], img, ann,
                  vx * sc, vc)
        while sent_kf < len(kf_idx) and kf_idx[sent_kf] <= i:
            k = kf_idx[sent_kf]
            kx, kc = viz.color_cloud(*ds.load_cloud(k), vcfg['max_depth_m'], vcfg['keyframe_point_step'])
            viz.keyframe(sent_kf, kx * hs[k] * g, kc)
            sent_kf += 1
        if i % (a.step * 25) == 0:
            # 地圖與配對線：關鍵幀＝每 kf_every 幀；配對畫到已經走過的部分
            done = pairs[(pairs.max(1) <= i)] if len(pairs) else pairs
            viz.graph(T[kf_idx[:sent_kf]], np.minimum((done - a0) // a.kf_every, max(sent_kf - 1, 0)))
        if a.fps > 0:
            wait = 1.0 / a.fps - (time.time() - t_last)
            if wait > 0:
                time.sleep(wait)
            t_last = time.time()
    viz.graph(T[kf_idx], (pairs - a0) // a.kf_every)
    viz.final((R_ref if R_ref is not None else T)[a0:a1], T[a0:a1])
    print('重播完成：/vslam/path_optimized＝%s，/vslam/path_odometry＝對照 %s（Sim(3) 對齊）' % (
        run.name, ref_path.name if R_ref is not None else '（無）'), flush=True)
    _ = cv2


if __name__ == '__main__':
    main()
