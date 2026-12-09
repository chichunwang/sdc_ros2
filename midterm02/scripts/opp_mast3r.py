#!/usr/bin/env python3
"""P4／F5：用 MASt3R 把「反向重訪」的兩趟接起來（Track2，2026-11-24）。

觀察（doc/03「目前遇到的問題」#1、outputs/cache/dev142、dev143）：
- 同一條路來回各走一次（Track2 55% 的幀），P1 只約束兩趟的橫向／垂直；沿線（各段長度怎麼分配）沒有任何量測。
  LoGeR 點雲 GICP 量不到沿線（斜率 −0.09），路面鳥瞰圖有隨距離的系統偏差（R1 0.273、路面高度 0.395）。
- 兩趟真正共同看到的是「兩車之間」的那段路與兩側立面：去程 a 往前看、回程 b 在 a 前方 8–25 m 往回看（相向配對）。
- MASt3R（3D 基礎模型的匹配頭）在相向配對上能給出幾何一致的對應：跨趟重投影中位數 1.0–1.5 px、90% 以上在 3 px 內；
  同方向對照組（BA 已有跨圈軌跡）量到的修正 ≈ 0、注入 +0.30 m 位移量回 −0.30（斜率 −1）。

模型：
- 每個相向配對 (a, b)：MASt3R 匹配 a↔b，再在各自那一趟內從同一批像素匹配到 a±3、a±6、b±3、b±6，組成跨趟短軌跡（最多 10 個觀測）。
- 量測（measure）：去程那組位姿固定，回程那組（b±6）整組一個剛體修正（6 自由度），點自由，最小化重投影（先寬核、再 Huber 3 px）。
  修正量就是「這條軌跡在這裡，兩趟之間的相對位姿誤差」；共變異數由 Schur complement 得到。
- P4（opposite_pgo.py --mast3r）：在 P1 的解上量每一對，轉成 a→b 的相對位姿邊，與 P1 的邊一起從 D8 初值重解。
- F5（droid_ba.py --cross-tracks）：跨趟軌跡本身（原始有畸變像素座標）加進 BA 的特徵軌跡，P4 的邊照舊當 between factor。

    docker/mast3r/run.sh python3 /workspace/midterm02/scripts/opp_mast3r.py match --from outputs/run/<P1> --calib-from outputs/run/<E27>
    （MASt3R 容器：需要 torch＋mast3r；measure／edges／cross_tracks 只需 numpy、scipy、cv2，可在 vslam 容器 import）
"""
import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'opp_mast3r-1'
W0, H0 = 1440, 928
WS, HS_FULL, CROP, HS = 512, 330, 5, 320      # MASt3R 輸入：縮成 512×330，裁掉上下 5 列 → 512×320（16 的倍數，同 dust3r）
SX, SY = WS / W0, HS_FULL / H0
HOOD_ROW = 860                               # 影像下緣是自車引擎蓋
OFFS = (-6, -3, 3, 6)                        # 每一趟內的匹配對象
STORE_CONF = 0.3                             # 存檔時保留的最低信心（使用時再用 CONF 篩）
CONF = 1.5                                   # MASt3R desc_conf 門檻（dev142：相向配對中位數約 0.7–1.2，門檻以上幾何一致）
# 相向配對：b 比 a 晚 MIN_GAP 幀以上、航向相反（cos < MIN_COS）、在 a 前方 AHEAD 公尺、橫向 < MAX_LAT（2.1 km 路長單位）
STEP, MIN_GAP, MIN_COS, AHEAD, AHEAD_TARGET, MAX_LAT = 5, 300, -0.87, (8.0, 25.0), 15.0, 6.0
ROUTE_M = 2100.0
CKPT = ROOT / 'outputs/cache/mast3r/checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth'
# 量測 → 邊：標準差 = max(INFLATE × Schur 標準差, 下限)（b 相機座標 [rx, ry, rz, tx, ty, tz]）
# 下限取實測雜訊（outputs/cache/dev145：相鄰配對相差 5 幀，差值的 MAD/√2；learned／F1weak／F1 三個版本一致）：
# 平移各分量 0.06–0.08 m、旋轉 0.43–0.50°（回程整組的航向與橫向耦合）→ 平移 0.07 m、旋轉 0.01 rad（旋轉只弱約束）
INFLATE = 3.0
SIGMA_FLOOR = np.array([0.01, 0.01, 0.01, 0.07, 0.07, 0.07])
MIN_POINTS, MAX_MED_PX = 60, 2.0             # 量測閘門：跨趟點數、回程那組重投影中位數


# ------------------------------------------------------------------ geometry helpers
def route_scale(T):
    return ROUTE_M / np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1).sum()


def frame_axes(T):
    up = -T[:, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    fwd = T[:, :3, 2] - (T[:, :3, 2] @ up)[:, None] * up
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    return up, fwd


def facing_pairs(T, step=STEP, targets=(AHEAD_TARGET,)):
    """去程 a 與回程 b 相向（b 在 a 前方、往 a 開過來）。T 以 2.1 km 路長縮放後選取。
    targets：每個 a 要配的 b 在前方幾公尺（預設只配 15 m 一個；多給幾個距離可在彎道、遮擋處提高覆蓋）。"""
    p = T[:, :3, 3] * route_scale(T)
    up, fwd = frame_axes(T)
    n, idx, pairs = len(T), np.arange(len(T)), []
    for a in range(10, n - 10, step):
        d = p - p[a]
        along, lat = d @ fwd[a], d @ np.cross(up, fwd[a])
        m = (idx > a + MIN_GAP) & (idx < n - 10) & (fwd @ fwd[a] < MIN_COS) & (along > AHEAD[0]) & (along < AHEAD[1]) \
            & (np.abs(lat) < MAX_LAT)
        if m.any():
            c = np.where(m)[0]
            for tg in targets:
                pair = (a, int(c[np.argmin(np.abs(along[c] - tg))]))
                if pair not in pairs:
                    pairs.append(pair)
    return pairs


def to_full(xy):
    return np.stack([(xy[:, 0] + 0.5) / SX - 0.5, (xy[:, 1] + CROP + 0.5) / SY - 0.5], 1)


def valid_px(xy):
    return (xy[:, 0] > 8) & (xy[:, 0] < W0 - 8) & (xy[:, 1] > 8) & (xy[:, 1] < HOOD_ROW)


def distort(uv, K, dist):
    """去畸變影像的像素 → 原始影像像素（OpenCV／GTSAM Cal3DS2 的徑向模型，正向計算，精確）。"""
    x = (uv[:, 0] - K[0, 2]) / K[0, 0]
    y = (uv[:, 1] - K[1, 2]) / K[1, 1]
    r2 = x * x + y * y
    g = 1 + dist[0] * r2 + dist[1] * r2 * r2
    return np.stack([K[0, 0] * x * g + K[0, 2], K[1, 1] * y * g + K[1, 2]], 1)


def proj(K, Rcw, tcw, X):
    Xc = X @ Rcw.T + tcw
    z = Xc[:, 2]
    return np.stack([K[0, 0] * Xc[:, 0] / z + K[0, 2], K[1, 1] * Xc[:, 1] / z + K[1, 2]], 1), z


def triangulate(K, Ts, uvs):
    Kinv, A = np.linalg.inv(K), []
    for T, uv in zip(Ts, uvs):
        Rcw = T[:3, :3].T
        P = np.hstack([Rcw, (-Rcw @ T[:3, 3])[:, None]])
        x = Kinv @ np.array([uv[0], uv[1], 1.0])
        A += [x[0] * P[2] - P[0], x[1] * P[2] - P[1]]
    X = np.linalg.svd(np.array(A))[2][-1]
    return X[:3] / X[3]


# ------------------------------------------------------------------ MASt3R matching (MASt3R container only)
class Matcher:
    def __init__(self, ts, data, K, dist):
        import torch
        sys.path.insert(0, '/opt/MASt3R-SLAM/thirdparty/mast3r')
        sys.path.insert(0, '/opt/MASt3R-SLAM/thirdparty/mast3r/dust3r')
        from mast3r.model import AsymmetricMASt3R
        from dust3r.inference import inference
        torch.serialization.add_safe_globals([argparse.Namespace])   # 官方 checkpoint 內含訓練參數
        self.torch, self.inference = torch, inference
        self.ts, self.data, self.K, self.dist = ts, data, K, dist
        self.model = AsymmetricMASt3R.from_pretrained(str(CKPT)).to('cuda').eval()
        self.cache = {}

    def view(self, i):
        if i not in self.cache:
            img = cv2.imread(str(self.data / 'images' / ('%s.jpg' % self.ts[i])))
            und = cv2.undistort(img, self.K, self.dist, None, self.K)
            small = cv2.resize(und, (WS, HS_FULL), interpolation=cv2.INTER_AREA)[CROP:CROP + HS]
            x = self.torch.from_numpy(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).float().permute(2, 0, 1) / 255.0
            self.cache[i] = dict(img=((x - 0.5) / 0.5)[None], true_shape=np.int32([[HS, WS]]), idx=i, instance=str(i))
            if len(self.cache) > 64:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[i]

    def match(self, i, j, q):
        """從影像 i 的像素 q（MASt3R 解析度）做雙向最近鄰到影像 j；回傳 j 的像素、是否互為最近鄰、信心（兩端較小者）。"""
        torch = self.torch
        with torch.no_grad():
            out = self.inference([(self.view(i), self.view(j))], self.model, 'cuda', batch_size=1, verbose=False)
            d1, d2 = out['pred1']['desc'][0].cuda(), out['pred2']['desc'][0].cuda()
            c1, c2 = out['pred1']['desc_conf'][0].cuda(), out['pred2']['desc_conf'][0].cuda()
            C = d1.shape[-1]
            D1, D2 = d1.reshape(-1, C), d2.reshape(-1, C)
            q = torch.as_tensor(q, device='cuda').long()
            xy2, ok, conf = torch.empty_like(q), torch.zeros(len(q), dtype=torch.bool, device='cuda'), torch.empty(len(q), device='cuda')
            for s in range(0, len(q), 2048):
                qq = q[s:s + 2048]
                nn12 = (d1[qq[:, 1], qq[:, 0]] @ D2.T).argmax(1)
                nn21 = (D2[nn12] @ D1.T).argmax(1)
                ok[s:s + 2048] = (torch.stack([nn21 % WS, nn21 // WS], 1) - qq).abs().max(1).values <= 1
                xy2[s:s + 2048] = torch.stack([nn12 % WS, nn12 // WS], 1)
                conf[s:s + 2048] = torch.minimum(c1[qq[:, 1], qq[:, 0]], c2.reshape(-1)[nn12])
        return xy2.cpu().numpy(), ok.cpu().numpy(), conf.cpu().numpy()


def match_pair(M, a, b, n_frames):
    gx, gy = np.meshgrid(np.arange(2, WS, 4), np.arange(2, HS, 4))
    q = np.stack([gx.ravel(), gy.ravel()], 1)
    xb, ok, cf = M.match(a, b, q)
    keep = ok & (cf > STORE_CONF) & valid_px(to_full(q)) & valid_px(to_full(xb))
    qa, qb, cc = q[keep], xb[keep], cf[keep]
    obs = {a: to_full(qa), b: to_full(qb)}
    have = {a: np.ones(len(qa), bool), b: np.ones(len(qa), bool)}
    conf = {a: cc, b: cc}
    for base, qq in ((a, qa), (b, qb)):
        for k in OFFS:
            f = base + k
            if f < 0 or f >= n_frames or len(qq) == 0:
                continue
            x2, ok2, cf2 = M.match(base, f, qq)
            full = to_full(x2)
            obs[f], have[f], conf[f] = full, ok2 & valid_px(full), cf2
    return dict(a=int(a), b=int(b), obs={k: v.astype(np.float32) for k, v in obs.items()}, have=have,
                conf={k: v.astype(np.float32) for k, v in conf.items()}, n_cross=int(len(qa)))


def filtered(p, conf=CONF):
    """信心 > conf 的跨趟匹配；同趟內的觀測也要信心 > conf。座標是去畸變影像的像素（float64）。"""
    a, b = p['a'], p['b']
    m = p['conf'][a] > conf
    obs = {f: v[m].astype(np.float64) for f, v in p['obs'].items()}
    have = {f: (np.ones(int(m.sum()), bool) if f in (a, b) else (p['have'][f][m] & (p['conf'][f][m] > conf)))
            for f in p['obs']}
    return obs, have


# ------------------------------------------------------------------ measurement: two-group mini bundle adjustment
def rodrigues(w):
    return cv2.Rodrigues(np.asarray(w, float).reshape(3, 1))[0]


def mini_ba(K, T, a, b, obs, have, sigma_px=1.5, huber_px=3.0, max_pts=800, seed=0):
    """去程（a±10 內的幀）位姿固定；回程（b±10）整組一個剛體修正 x = (ω, δt)（以 b 的相機中心為旋轉中心，世界座標）。
    回傳 x、6×6 共變異數（Schur complement）、點數、回程觀測重投影中位數。"""
    fa = [f for f in obs if abs(f - a) <= 10]
    fb = [f for f in obs if abs(f - b) <= 10]
    n = len(obs[a])
    if n < 30:
        return None
    na = np.sum([have[f] for f in fa], axis=0)
    nb = np.sum([have[f] for f in fb], axis=0)
    cand = np.where((na >= 2) & (nb >= 2))[0]
    rng = np.random.default_rng(seed)
    if len(cand) > 3 * max_pts:
        cand = np.sort(rng.choice(cand, 3 * max_pts, replace=False))
    X, use = np.zeros((n, 3)), np.zeros(n, bool)
    for j in cand:   # 點的初值：只用去程三角化（需要視差、在相機前方、重投影 < 4 px）
        fs = [f for f in fa if have[f][j]]
        Xj = triangulate(K, [T[f] for f in fs], [obs[f][j] for f in fs])
        good = True
        for f in fs:
            Rcw = T[f, :3, :3].T
            uv, z = proj(K, Rcw, -Rcw @ T[f, :3, 3], Xj[None])
            good &= bool(1.0 < z[0] < 60 and np.linalg.norm(uv[0] - obs[f][j]) < 4)
        if good:
            X[j], use[j] = Xj, True
    idx = np.where(use)[0]
    if len(idx) < 30:
        return None
    if len(idx) > max_pts:
        idx = np.sort(rng.choice(idx, max_pts, replace=False))
    frames, pb = fa + fb, T[b, :3, 3].copy()
    inb = np.array([f in fb for f in frames])
    ob = [(fi, jj) for jj, j in enumerate(idx) for fi, f in enumerate(frames) if have[f][j]]
    of = np.array([o[0] for o in ob])
    oj = np.array([o[1] for o in ob])
    uv_obs = np.array([obs[frames[fi]][idx[jj]] for fi, jj in ob])
    isb = inb[of]

    def fun(x):
        dR, Xs, r = rodrigues(x[:3]), x[6:].reshape(-1, 3), np.empty((len(ob), 2))
        for fi, f in enumerate(frames):
            m = of == fi
            if not m.any():
                continue
            R, p = T[f, :3, :3], T[f, :3, 3]
            if inb[fi]:
                R, p = dR @ R, pb + dR @ (p - pb) + x[3:6]
            uv, _ = proj(K, R.T, -R.T @ p, Xs[oj[m]])
            r[m] = (uv - uv_obs[m]) / sigma_px
        return r.ravel()

    sp = lil_matrix((2 * len(ob), 6 + 3 * len(idx)), dtype=int)
    for k in range(len(ob)):
        if isb[k]:
            sp[2 * k:2 * k + 2, :6] = 1
        sp[2 * k:2 * k + 2, 6 + 3 * oj[k]:9 + 3 * oj[k]] = 1
    x0 = np.concatenate([np.zeros(6), X[idx].ravel()])
    # 先用寬核（初始錯位可達 1 m，Huber 會把它當離群值而收斂不到），再用 Huber 3 px
    res = least_squares(fun, x0, jac_sparsity=sp, loss='soft_l1', f_scale=30.0 / sigma_px, x_scale='jac', max_nfev=100)
    res = least_squares(fun, res.x, jac_sparsity=sp, loss='huber', f_scale=huber_px / sigma_px, x_scale='jac',
                        max_nfev=200, ftol=1e-10, xtol=1e-10)
    e = np.linalg.norm(res.fun.reshape(-1, 2) * sigma_px, axis=1)
    J = res.jac.tocsc()
    Jp = J[:, :6].toarray()
    S = Jp.T @ Jp
    for jj in range(len(idx)):
        Jx = J[:, 6 + 3 * jj:9 + 3 * jj]
        rows = np.unique(Jx.nonzero()[0])
        if len(rows):
            Jxd = Jx[rows].toarray()
            Hpx = Jp[rows].T @ Jxd
            S -= Hpx @ np.linalg.solve(Jxd.T @ Jxd + 1e-9 * np.eye(3), Hpx.T)
    try:
        cov = np.linalg.inv(S) * np.sum(res.fun ** 2) / max(1, len(res.fun) - len(x0))
    except np.linalg.LinAlgError:
        return None
    return dict(x=res.x[:6], cov=cov, npts=int(len(idx)), med_px_b=float(np.median(e[isb])),
                in3_b=float(np.mean(e[isb] < 3)))


_CTX = {}


def _measure_one(k):
    Ts, K, conf, up, fwd = _CTX['Ts'], _CTX['K'], _CTX['conf'], _CTX['up'], _CTX['fwd']
    p = _CTX['tracks']['pairs'][k]
    a, b = p['a'], p['b']
    obs, have = filtered(p, conf)
    sol = mini_ba(K, Ts, a, b, obs, have) if len(obs[a]) >= 30 else None
    row = dict(a=a, b=b, n_cross=int(len(obs[a])), accepted=False)
    if sol is not None:
        lat = np.cross(up, fwd[a])
        dt, C = sol['x'][3:6], sol['cov'][3:6, 3:6]
        row.update(npts=sol['npts'], med_px_b=sol['med_px_b'], in3_b=sol['in3_b'],
                   along=float(dt @ fwd[a]), lateral=float(dt @ lat), vertical=float(dt @ up),
                   yaw_deg=float(np.degrees(sol['x'][:3] @ up)), rot_deg=float(np.degrees(np.linalg.norm(sol['x'][:3]))),
                   sd_along=float(np.sqrt(fwd[a] @ C @ fwd[a])), sd_lateral=float(np.sqrt(lat @ C @ lat)),
                   accepted=bool(sol['npts'] >= MIN_POINTS and sol['med_px_b'] <= MAX_MED_PX))
        row['_sol'] = sol
    return row


def measure(T, tracks, K, conf=CONF, jobs=12):
    """每一對在位姿 T 上量兩趟的相對位姿誤差（各對獨立，multiprocessing fork 平行）。
    T 以 2.1 km 路長縮放後量（閾值都以公尺設計）；回傳 (rows, 縮放倍數)，rows 的公尺值是縮放後的單位。"""
    from multiprocessing import get_context
    sc = route_scale(T)
    Ts = T.copy()
    Ts[:, :3, 3] *= sc
    up, fwd = frame_axes(Ts)
    _CTX.update(Ts=Ts, K=K, conf=conf, up=up, fwd=fwd, tracks=tracks)
    n = len(tracks['pairs'])
    if jobs > 1:
        with get_context('fork').Pool(jobs) as pool:
            out = pool.map(_measure_one, range(n), chunksize=2)
    else:
        out = [_measure_one(k) for k in range(n)]
    return out, sc


def write_measure(path, rows):
    keys = ['a', 'b', 'n_cross', 'npts', 'med_px_b', 'in3_b', 'along', 'lateral', 'vertical', 'yaw_deg', 'rot_deg',
            'sd_along', 'sd_lateral', 'accepted', 'used']
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def edges(T, rows, sc):
    """量測 → a→b 的相對位姿邊（Z = T_a⁻¹ · T_b 修正後），標準差在 b 的相機座標 [rx, ry, rz, tx, ty, tz]（T 的單位）。"""
    E = []
    for r in rows:
        if not r['accepted']:
            continue
        sol, a, b = r['_sol'], r['a'], r['b']
        dR = rodrigues(sol['x'][:3])
        Rb, pb = T[b, :3, :3], T[b, :3, 3]
        Tb = np.eye(4)
        Tb[:3, :3], Tb[:3, 3] = dR @ Rb, pb + sol['x'][3:6] / sc
        Z = np.linalg.inv(T[a]) @ Tb
        G = np.zeros((6, 6))
        G[:3, :3], G[3:, 3:] = Rb.T, Rb.T / sc       # 世界座標的 (ω, δt[公尺]) → b 相機座標的 (ω_b, v_b[T 單位])
        sd = np.sqrt(np.diag(G @ sol['cov'] @ G.T))
        sig = np.maximum(INFLATE * sd, SIGMA_FLOOR * np.r_[1, 1, 1, [1 / sc] * 3])
        E.append((a, b, Z, sig))
    return E


def cross_tracks(tracks, kpts, links, conf=CONF):
    """把跨趟短軌跡接進 BA 的輸入：每一對的觀測（去畸變像素 → 原始像素）附加到各幀特徵點後面，加上 a↔b、a↔a±k、b↔b±k 的匹配。
    每一對的特徵點互不共用，所以只會形成新的軌跡，不會和既有軌跡衝突。回傳新的 kpts、links 與統計。"""
    K, dist = np.array(tracks['meta']['K']), np.array(tracks['meta']['dist'])
    add = [[] for _ in kpts]
    count = [len(k) for k in kpts]
    new_links, n_obs, n_pairs = [], 0, 0
    for p in tracks['pairs']:
        a, b = p['a'], p['b']
        obs, have = filtered(p, conf)
        if len(obs[a]) < 30:
            continue
        n_pairs += 1
        fid = {}
        for f, uv in obs.items():
            m = have[f]
            ids = np.full(len(m), -1, np.int64)
            ids[m] = count[f] + np.arange(int(m.sum()))
            count[f] += int(m.sum())
            add[f].append(distort(uv[m], K, dist))
            fid[f] = ids
            n_obs += int(m.sum())
        for base in (a, b):
            for f in obs:
                if f == base or (f not in (a, b) and abs(f - base) > 10):
                    continue
                if base == b and f == a:
                    continue
                i, j = (base, f) if base < f else (f, base)
                m = (fid[i] >= 0) & (fid[j] >= 0)
                if m.any():
                    new_links.append((i, j, np.stack([fid[i][m], fid[j][m]], 1)))
    kp = [np.vstack([np.asarray(k, np.float64).reshape(-1, 2)] + x) if x else k for k, x in zip(kpts, add)]
    return kp, list(links) + new_links, dict(pairs_used=n_pairs, observations=n_obs, links=len(new_links), conf=conf)


# ------------------------------------------------------------------ CLI: match
def main():
    sys.path.insert(0, str(ROOT / 'scripts'))
    from create_run import create_run, digest
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['match'])
    ap.add_argument('--from', dest='src', required=True, help='P1 的 run（用它的位姿選相向配對）')
    ap.add_argument('--calib-from', required=True, help='BA 輸入的 gslam run（E27；用它的自校正去畸變）')
    ap.add_argument('--ahead', default='15', help='每個 a 配的 b 在前方幾公尺，逗號分隔（預設 15；例如 10,15,20 提高覆蓋）')
    a = ap.parse_args()
    import torch
    torch.manual_seed(0)
    np.random.seed(0)
    src = ROOT / a.src if not Path(a.src).is_absolute() else Path(a.src)
    csrc = ROOT / a.calib_from if not Path(a.calib_from).is_absolute() else Path(a.calib_from)
    sinfo = json.loads((src / 'test_info.json').read_text())
    track = sinfo['track']
    data = ROOT / ('data/data_VSLAM-T%d/Track%d/data' % (int(track), int(track)))
    rows = list(csv.reader(open(src / ('result_%d.csv' % int(track)))))[1:]
    ts = [r[0] for r in rows]
    T = np.array([[float(x) for x in r[1:]] for r in rows]).reshape(-1, 4, 4)
    c = json.loads((csrc / 'test_info.json').read_text())['summary']['graph']['bundle']['calibration']
    K = np.array([[c['fx'], 0, c['cx']], [0, c['fy'], c['cy']], [0, 0, 1.0]])
    dist = np.array([c['k1'], c['k2'], 0, 0, 0.0])
    run = create_run('full', track)
    info_path = run / 'test_info.json'
    info = json.loads(info_path.read_text())
    t0 = time.time()
    targets = tuple(float(x) for x in a.ahead.split(','))
    pairs = facing_pairs(T, targets=targets)
    print('facing pairs: %d' % len(pairs), flush=True)
    M = Matcher(ts, data, K, dist)
    out = []
    for k, (i, j) in enumerate(pairs):
        out.append(match_pair(M, i, j, len(T)))
        if k % 20 == 0:
            print('%d/%d  a=%d b=%d cross=%d  %.0fs' % (k + 1, len(pairs), i, j, out[-1]['n_cross'], time.time() - t0), flush=True)
    meta = dict(version=VERSION, sel_run=str(src.relative_to(ROOT)), cal_run=str(csrc.relative_to(ROOT)), K=K.tolist(),
                dist=dist.tolist(), offs=list(OFFS), step=STEP, ahead_targets=list(targets), min_gap=MIN_GAP, min_cos=MIN_COS, ahead=list(AHEAD),
                max_lat=MAX_LAT, store_conf=STORE_CONF, ckpt=CKPT.name, resize=[WS, HS_FULL, CROP], hood_row=HOOD_ROW)
    (run / 'debug').mkdir(exist_ok=True)
    with open(run / 'debug' / 'opp_mast3r_tracks.pkl', 'wb') as fh:
        pickle.dump(dict(meta=meta, pairs=out), fh)
    info.update(status='success', experiment='M3_opp_mast3r_match', version=VERSION, frame_count=len(T),
                parameters=dict(source_run=meta['sel_run'], source_result_sha256=digest(src / ('result_%d.csv' % int(track))),
                                calib_run=meta['cal_run'], **{k: v for k, v in meta.items() if k not in ('sel_run', 'cal_run')}),
                timings_seconds=dict(match=time.time() - t0),
                summary=dict(pairs=len(out), pairs_conf_ok=int(sum(np.sum(p['conf'][p['a']] > CONF) >= 30 for p in out)),
                             tracks_file_sha256=digest(run / 'debug' / 'opp_mast3r_tracks.pkl')),
                note='MASt3R 相向配對匹配（不產生位姿）；P4：opposite_pgo.py --mast3r，F5：droid_ba.py --cross-tracks')
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n')
    print('run:', run)


if __name__ == '__main__':
    main()
