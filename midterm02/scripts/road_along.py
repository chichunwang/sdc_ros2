#!/usr/bin/env python3
"""P3：反向重訪的沿線量測，改用「路面鳥瞰圖」（2026-11-22，outputs/cache/dev80–dev82）。

問題：同一條路來回各走一次時，P1 只約束橫向、垂直、俯仰、側傾；沿線（兩次經過在街道方向上錯開多少）沒有可靠的量測，
各合理解的差異集中在這個方向（dev79：反向路段佔路線 55%，沿線差是同方向重訪路段的 2 倍）。

觀察（dev80）：LoGeR 點雲的 GICP 根本量不到沿線位移。把一側子圖沿街道搬已知的 1 m 再配準，沿線修正量的斜率中位數只有 −0.09
（理想 −1）；同樣的測試搬橫向，斜率 −0.98。街道兩側是平行的牆面，點雲在沿線方向沒有可對準的結構，GICP 只回傳初值附近的值。
P2 的失敗與過去交叉驗證表中的「沿線」欄都是這個原因。

假說：兩次經過唯一以相同方式看到的東西是路面。把影像投影到路面上（鳥瞰圖）後，同一塊路面不再跟視角有關；
虛線端點、停止線、斑馬線、人孔、補丁都有沿線方向的邊緣。

做法（每一對反向配對 a、b，用目前的位姿）：
1. 地面平面：兩側 LoGeR 路面點（相機下方）在中點 10 單位內的穩健平面擬合（P1 已把兩側高度對齊）。
2. 兩側各把駛近的 45 幀影像投影到平面上 20×12 單位的格子（5 cm），權重 1/z²，只用 2.5–14 單位內的路面、避開引擎蓋。
3. 高通後取沿線方向的梯度（長條縱向標線的沿線梯度是 0，只留端點與橫向結構），用 b 側中央 12×8 單位在 a 側做 NCC 匹配。
4. 匹配位移 → 把 b 側沿它的前進方向搬多少才對齊（沿線修正量）。只採用峰值 > 0.15、第二高峰 < 0.8 倍峰值（不會混淆）的配對。

驗證（不用分數；F1 位姿，190 對）：
- 已知位移測試：沿線斜率中位數 −1.00（GICP −0.09）。
- 前半／後半段影像分開量：差異中位數 0.07–0.13 單位。依距離分段與 cy ±5 px 測試：近距離段不受俯仰誤差影響，偏差不是投影造成的。
- 跨解一致性：P1、D8、F1weak 與 F1 的「兩次經過的沿線間距」原本差 0.80／1.13／0.27，加上各自量到的修正後只差 0.21／0.25／0.04，
  相關 0.97–0.98。量測確實反映真實的沿線位置，不是方法本身的假象。
標準差 0.15：兩個獨立量測的差 RMS 0.21 ÷ √2。

road_along-2（2026-11-22，outputs/cache/dev94、dev95）：看了「只有白／黃漆面偵測才可信、但前後半段差很大」配對的照片與鳥瞰圖，找到兩個原因，原版也受影響：
1. 路面以外的東西（人行道鋪面、停放的白／銀色車）。高出路面 Δh 的點用路面平面投影會被推遠 d·Δh/(h−Δh)，兩個方向相反
   （0.15 m 的路緣在 8 m 外約 0.9 m）。→ 可行駛路面遮罩：兩側 LoGeR 點在每 0.25 單位格子的高度中位數與路中央參考值差 < 0.07、
   分布（p90−p10）< 0.25 才算路面（高度圖：路面 ±0.05、寬約 0.11；人行道 +0.1–0.2；車與植物更高），再內縮一格。
2. 中央虛線的週期（約 4 m）落在 ±4 的搜尋範圍內，前後半段會對到隔壁那段虛線（差 2.9–4.4）。→ 峰值與第二高峰都只在
   沿線 ±2（＝原本的修正量上限）、橫向 ±1（P1 已對齊橫向）內找；樣板大小不變。
結果（dev95，各組位姿）：P1 位姿可信配對 46 → 68、前後半段差 p90 0.73 → 0.43；跨解誤差不變或較小（D8 0.28 → 0.21）。
白／黃漆面偵測加上遮罩後只剩 20 對（多出來的配對主要就是路面外的物體），不採用。

這個模組只做量測；邊的建立與 pose graph 在 opposite_pgo.py（--along-road）。
"""
import cv2
import numpy as np

VERSION = 'road_along-2'
RES = 0.05                      # 鳥瞰圖格子（位姿單位，約公尺）
AL, LAT = 10.0, 6.0             # 格子半長：沿線、橫向
TAL, TLAT = 6.0, 4.0            # 匹配樣板（b 側中央）半長；完整的相關圖範圍 = 差值：沿線 ±4、橫向 ±2
WIN_AL, WIN_LAT = 2.0, 1.0      # 只在這個範圍內找峰值與第二高峰（road_along-2）
MASK_CELL, MASK_HMAX, MASK_SPREAD, MASK_MIN_PTS = 0.25, 0.07, 0.25, 3   # 可行駛路面遮罩（road_along-2）
ZMIN, ZMAX = 2.5, 14.0          # 只用相機前方這段距離內的路面
VMAX = 870                      # Track2 影像這列以下是引擎蓋
HP_SIGMA = 0.4                  # 高通：減去這個尺寸（單位）的高斯模糊，去掉光照與陰影的緩慢變化
GROUND_RADIUS, GROUND_BELOW = 10.0, 0.6   # 地面平面擬合：中點水平距離內、比相機低這麼多以上的 LoGeR 點
MIN_PEAK, MAX_SECOND_RATIO = 0.15, 0.8    # 可信度閘門（dev81／dev82d 驗證時固定的值）
MAX_CORRECTION = 2.0            # 修正量上限（超過＝匹配到別的結構）
SIGMA = 0.15                    # 邊的沿線標準差（單位）


class Ctx:
    """子程序共用（fork 繼承）：T 位姿、ts 時間戳、data 資料夾、Kc／dist 自校正內參、cloud(i, max_depth) → 第 i 幀 LoGeR 世界座標點、
    approach 駛近幀數、up 上方向。"""
    T = ts = data = Kc = dist = cloud = up = None
    approach = 45


def frames(c):
    return list(range(max(0, c - Ctx.approach), c + 1))


def ground_plane(a, b, m):
    """兩側 LoGeR 路面點的穩健平面 n·x + d = 0（n 朝上）。點太少回傳 None。"""
    up = Ctx.up
    pts = []
    for c in (a, b):
        for i in frames(c)[::5]:
            P = Ctx.cloud(i, 15.0)
            below = (P - Ctx.T[i, :3, 3]) @ up < -GROUND_BELOW
            q = P - m
            near = np.linalg.norm(q - np.outer(q @ up, up), axis=1) < GROUND_RADIUS
            pts.append(P[below & near])
    P = np.concatenate(pts)
    if len(P) < 200:
        return None
    n, d = up.copy(), -float((P @ up).mean())
    for _ in range(8):   # IRLS：殘差大於 2σ 的點降權、大於 6σ 的丟掉（路邊、車輛）
        r = P @ n + d
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-3
        w = 1.0 / np.maximum(1.0, np.abs(r) / (2 * s))
        w[np.abs(r) > 6 * s] = 0
        c0 = np.average(P, axis=0, weights=w)
        _, _, Vt = np.linalg.svd((P - c0) * np.sqrt(w)[:, None], full_matrices=False)
        n = Vt[2] * np.sign(Vt[2] @ up)
        d = -float(c0 @ n)
    return n, d


def grid(m, e_al, e_lat, n, d):
    al = np.arange(-AL, AL, RES) + RES / 2
    lt = np.arange(-LAT, LAT, RES) + RES / 2
    G = m + al[None, :, None] * e_al + lt[:, None, None] * e_lat       # 列＝橫向、行＝沿線
    return G - ((G @ n) + d)[..., None] * n                             # 投到平面上


def mosaic(G, fr, imgs, T=None):
    """把幀 fr 的灰階影像投影到格子 G（世界座標）上，權重 1/z²。回傳 (影像, 有效遮罩)。"""
    T = Ctx.T if T is None else T
    K, dist = Ctx.Kc, Ctx.dist
    acc = np.zeros(G.shape[:2], np.float32)
    wsum = np.zeros_like(acc)
    for i in fr:
        Xc = (G - T[i, :3, 3]) @ T[i, :3, :3]
        z = Xc[..., 2]
        ok = (z > ZMIN) & (z < ZMAX)
        zs = np.where(ok, z, 1.0)
        x, y = Xc[..., 0] / zs, Xc[..., 1] / zs
        r2 = x * x + y * y
        f = 1 + dist[0] * r2 + dist[1] * r2 * r2
        u = (K[0, 0] * x * f + K[0, 2]).astype(np.float32)
        v = (K[1, 1] * y * f + K[1, 2]).astype(np.float32)
        ok &= (u > 1) & (u < imgs[i].shape[1] - 2) & (v > 1) & (v < VMAX)
        s = cv2.remap(imgs[i], u, v, cv2.INTER_LINEAR)
        w = np.where(ok, 1.0 / (z * z + 1e-6), 0).astype(np.float32)
        acc += w * s
        wsum += w
    return np.where(wsum > 0, acc / np.maximum(wsum, 1e-12), 0).astype(np.float32), wsum > 0


def along_gradient(M, valid):
    """高通（減去局部平均）後的沿線方向梯度；無效區為 0。"""
    k = int(4 * HP_SIGMA / RES) | 1
    wv = cv2.GaussianBlur(valid.astype(np.float32), (k, k), HP_SIGMA / RES)
    bl = cv2.GaussianBlur(np.where(valid, M, 0).astype(np.float32), (k, k), HP_SIGMA / RES) / np.maximum(wv, 1e-3)
    H = np.where(valid & (wv > 0.5), M - bl, 0).astype(np.float32)
    g = cv2.Sobel(H, cv2.CV_32F, 1, 0, ksize=5)
    return np.where(H != 0, g, 0).astype(np.float32)


def road_mask(a, b, G, n, d):
    """可行駛路面遮罩（road_along-2）：兩側 LoGeR 點在每 MASK_CELL 格子的高度（相對擬合平面）。
    中位數與路中央 3 單位的參考值差 < MASK_HMAX、p90−p10 < MASK_SPREAD 的格子算路面，再內縮一格，放大回 G 的解析度。"""
    o = G[G.shape[0] // 2, G.shape[1] // 2]
    e_al = G[0, 1] - G[0, 0]
    e_al /= np.linalg.norm(e_al)
    e_lat = G[1, 0] - G[0, 0]
    e_lat /= np.linalg.norm(e_lat)
    P = np.concatenate([Ctx.cloud(i, 15.0) for c in (a, b) for i in frames(c)[::3]])
    h = P @ n + d
    q = P - o
    u = np.floor((q @ e_al + AL) / MASK_CELL).astype(int)
    v = np.floor((q @ e_lat + LAT) / MASK_CELL).astype(int)
    nu, nv = int(round(2 * AL / MASK_CELL)), int(round(2 * LAT / MASK_CELL))
    ok = (u >= 0) & (u < nu) & (v >= 0) & (v < nv) & (h > -1.0) & (h < 2.5)
    key = v[ok] * nu + u[ok]
    hh = h[ok]
    order = np.argsort(key, kind='stable')
    key, hh = key[order], hh[order]
    med = np.full(nv * nu, np.nan)
    spr = np.full(nv * nu, np.inf)
    starts = np.r_[0, np.flatnonzero(np.diff(key)) + 1] if len(key) else np.zeros(0, int)
    for s, e in zip(starts, np.r_[starts[1:], len(key)]):
        if e - s >= MASK_MIN_PTS:
            med[key[s]] = np.median(hh[s:e])
            spr[key[s]] = np.subtract(*np.percentile(hh[s:e], [90, 10]))
    med, spr = med.reshape(nv, nu), spr.reshape(nv, nu)
    centre = np.abs((np.arange(nv) + 0.5) * MASK_CELL - LAT) < 1.5
    ref = np.nanmedian(med[centre]) if np.isfinite(med[centre]).any() else 0.0
    with np.errstate(invalid='ignore'):
        M = np.isfinite(med) & (np.abs(med - ref) < MASK_HMAX) & (spr < MASK_SPREAD)
    M = cv2.erode(M.astype(np.uint8), np.ones((3, 3), np.uint8))
    return cv2.resize(M, (G.shape[1], G.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def match(FA, FB):
    """FB 中央樣板在 FA 裡的最佳位移 → (沿線, 橫向, 峰值, 第二高峰)；樣板有效面積不足回傳 None。
    位移 s 的意思：b 側的內容出現在 a 側的 x + s，所以 b 側要搬 +s 才對齊。
    峰值與第二高峰只在沿線 ±WIN_AL、橫向 ±WIN_LAT 內找（road_along-2：避開虛線週期造成的混淆）。"""
    ta, tl = int(TAL / RES), int(TLAT / RES)
    ca, cl = FB.shape[1] // 2, FB.shape[0] // 2
    tpl = FB[cl - tl:cl + tl, ca - ta:ca + ta]
    if np.count_nonzero(tpl) < 0.25 * tpl.size:     # 遮罩之後只剩路面，門檻 0.4 → 0.25
        return None
    R = cv2.matchTemplate(FA, tpl, cv2.TM_CCOEFF_NORMED)
    oy, ox = (R.shape[0] - 1) / 2, (R.shape[1] - 1) / 2
    wy, wx = int(WIN_LAT / RES), int(WIN_AL / RES)
    y0, x0 = int(round(oy)) - wy, int(round(ox)) - wx
    W = R[y0:y0 + 2 * wy + 1, x0:x0 + 2 * wx + 1]
    iy, ix = np.unravel_index(np.argmax(W), W.shape)

    def sub(r, i):   # 拋物線次像素
        if 0 < i < len(r) - 1:
            den = r[i - 1] - 2 * r[i] + r[i + 1]
            return i + (0.5 * (r[i - 1] - r[i + 1]) / den if den < 0 else 0.0)
        return float(i)
    r0 = int(0.5 / RES)
    far = np.ones_like(W, bool)
    far[max(0, iy - r0):iy + r0 + 1, max(0, ix - r0):ix + r0 + 1] = False
    return ((sub(W[iy], ix) + x0 - ox) * RES, (sub(W[:, ix], iy) + y0 - oy) * RES, float(W[iy, ix]),
            float(W[far].max()) if far.any() else -1.0)


def measure(pair, T=None):
    """配對 (a, b) 的路面沿線量測 → dict(along, lateral, peak, second, accepted)；沒有足夠的路面回傳 None。
    along：b 側沿它的水平前進方向要搬多少才與 a 側對齊（單位）。"""
    T = Ctx.T if T is None else T
    a, b = pair
    up = Ctx.up
    m = 0.5 * (T[a, :3, 3] + T[b, :3, 3])
    fa = T[a, :3, 2] - (T[a, :3, 2] @ up) * up
    fb = T[b, :3, 2] - (T[b, :3, 2] @ up) * up
    fa /= np.linalg.norm(fa)
    fb /= np.linalg.norm(fb)
    pl = ground_plane(a, b, m)
    if pl is None:
        return None
    n, d = pl
    e_al = fa - (fa @ n) * n
    e_al /= np.linalg.norm(e_al)
    e_lat = np.cross(n, e_al)
    G = grid(m, e_al, e_lat, n, d)
    imgs = {i: cv2.imread(str(Ctx.data / 'images' / ('%s.jpg' % Ctx.ts[i])), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            for i in frames(a) + frames(b)}
    road = road_mask(a, b, G, n, d)
    r = match(np.where(road, along_gradient(*mosaic(G, frames(a), imgs, T)), 0).astype(np.float32),
              np.where(road, along_gradient(*mosaic(G, frames(b), imgs, T)), 0).astype(np.float32))
    if r is None:
        return None
    sh_al, sh_lat, peak, second = r
    corr = sh_al * e_al + sh_lat * e_lat
    along = float(corr @ fb)
    ok = peak > MIN_PEAK and second < MAX_SECOND_RATIO * peak and abs(along) <= MAX_CORRECTION
    return dict(along=along, lateral=float(corr @ np.cross(up, fb)), peak=peak, second=second, accepted=bool(ok))
