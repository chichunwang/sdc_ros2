"""孔徑問題（aperture problem）：依特徵附近的影像結構，給每個觀測方向性的定位不確定度。

觀察（2026-11-25，doc/03「Public 結果與鏡頭檢查」）：MASt3R 相向配對的匹配幾乎都在路面，修正量最大的幾對只落在雙黃線上。
線條上的點沿著線滑動時，影像看起來幾乎一樣，所以「沿線方向的位置」本來就量不準；但整組匹配一起滑動在幾何上仍然自洽，
BA 的重投影殘差看不出來。同樣的問題也存在於 BA 本身的 SIFT／SuperPoint 觀測：前進時，和行進方向平行的車道線
會投影成通過消失點（≈ 前進方向）的直線，線上的點在相鄰幀之間也是沿著這條線移動——剛好就是決定深度（也就是沿線尺度）的方向。

模型：Lucas–Kanade 的定位誤差共變異數 ∝ 結構張量 S 的反矩陣，S = Σ_w ∇I ∇Iᵀ（高斯窗加權）。
S 的特徵值 λ1 ≥ λ2：跨過線條（梯度方向）的資訊多、沿著線條的資訊少。
這裡只改「方向」不改「整體權重」：資訊矩陣 A = S / λ1，梯度方向的權重固定為 1（= 原本的 pixel_sigma），
沿線方向的標準差變成 pixel_sigma × sqrt(λ1 / λ2)，上限 max_ratio 倍（再大就等同不提供那個方向的資訊）。
角點（λ1 ≈ λ2）幾乎不變；紋理太弱（λ1 < min_lambda）的特徵維持等向。
"""
import cv2
import numpy as np


def structure_info(gray, kpts, sigma_d=1.0, sigma_w=3.0, max_ratio=10.0, min_lambda=1.0):
    """回傳每個特徵的正規化資訊矩陣 [a11, a12, a22]（N×3）、λ2/λ1（N）與梯度方向角（N，弧度）。

    gray：灰階影像（uint8 或 float，0–255）；kpts：N×2 像素座標（與影像同一組座標）。
    sigma_d：取梯度前的高斯平滑（px）；sigma_w：結構張量的高斯窗（px，SuperPoint 的 NMS 半徑約 4 px）。
    """
    kpts = np.asarray(kpts, dtype=np.float64).reshape(-1, 2)
    if len(kpts) == 0:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0)
    g = cv2.GaussianBlur(np.asarray(gray, dtype=np.float32), (0, 0), sigma_d)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0   # intensity per pixel
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma_w)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma_w)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma_w)
    h, w = g.shape
    x = np.clip(np.round(kpts[:, 0]).astype(np.int64), 0, w - 1)
    y = np.clip(np.round(kpts[:, 1]).astype(np.int64), 0, h - 1)
    a, b, c = jxx[y, x].astype(np.float64), jxy[y, x].astype(np.float64), jyy[y, x].astype(np.float64)
    tr, dt = a + c, np.sqrt(np.maximum((a - c) ** 2 + 4 * b * b, 0.0))
    l1, l2 = 0.5 * (tr + dt), np.maximum(0.5 * (tr - dt), 0.0)
    theta = 0.5 * np.arctan2(2 * b, a - c)            # direction of the λ1 eigenvector (gradient direction)
    ratio = np.clip(l2 / np.maximum(l1, 1e-12), 1.0 / max_ratio ** 2, 1.0)
    weak = l1 < min_lambda                              # untextured: keep isotropic
    ratio[weak] = 1.0
    return info_from(theta, ratio), ratio, theta


def info_from(theta, ratio):
    """A = R(θ) diag(1, ratio) R(θ)ᵀ 的三個獨立元素 [a11, a12, a22]。"""
    cs, sn = np.cos(theta), np.sin(theta)
    a11 = cs * cs + ratio * sn * sn
    a12 = cs * sn * (1.0 - ratio)
    a22 = sn * sn + ratio * cs * cs
    return np.stack([a11, a12, a22], 1)


def whitened_error(d, info):
    """d：N×2 殘差（px）；info：N×3。回傳 sqrt(dᵀ A d)（以梯度方向的 px 為單位）。"""
    return np.sqrt(np.maximum(info[:, 0] * d[:, 0] ** 2 + 2 * info[:, 1] * d[:, 0] * d[:, 1] + info[:, 2] * d[:, 1] ** 2, 0.0))


def quantize(info, angle_step_deg=5.0, log_ratio_step=0.1):
    """把資訊矩陣量化成 (角度級, 比例級)，同一級共用一個 GTSAM noise model；回傳 (級別 N×2, 每級的 [a11,a12,a22])。"""
    a, b, c = info[:, 0], info[:, 1], info[:, 2]
    tr, dt = a + c, np.sqrt(np.maximum((a - c) ** 2 + 4 * b * b, 0.0))
    l1, l2 = 0.5 * (tr + dt), 0.5 * (tr - dt)
    ratio = np.clip(l2 / np.maximum(l1, 1e-12), 1e-6, 1.0)
    theta = np.mod(0.5 * np.arctan2(2 * b, a - c), np.pi)
    qa = np.round(np.degrees(theta) / angle_step_deg).astype(np.int64) % int(round(180 / angle_step_deg))
    qr = np.round(-np.log10(ratio) / log_ratio_step).astype(np.int64)
    qa[qr == 0] = 0                                     # isotropic: angle irrelevant
    keys = np.stack([qa, qr], 1)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    reps = info_from(np.radians(uniq[:, 0] * angle_step_deg), 10.0 ** (-uniq[:, 1] * log_ratio_step))
    return inv.ravel(), reps
