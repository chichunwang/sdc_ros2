"""孔徑模型（gslam/aperture.py）的合成檢查：結構張量方向、量化、加權誤差，以及 BA 在「沿線滑動」的觀測下是否較準。"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'vslam'))

from gslam import aperture, bundle, se3  # noqa: E402

K = np.array([[1040.0, 0, 720.0], [0, 1038.0, 464.0], [0, 0, 1]])
CFG = dict(min_track_length=3, min_tracks=50, min_parallax_deg=1.0, triangulation_gate_px=30.0, max_observations=0,
           pixel_sigma=1.0, huber_k=1.345, prune_px=4.0, rounds=2, max_iterations=60, relative_error_tol=1e-7,
           prior_sigma=1e-4, lap_gap_frames=200)


def project(T, X):
    Xc = (X - T[:3, 3]) @ T[:3, :3]
    return np.c_[K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2], K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]], Xc[:, 2]


def line_scene(seed=0, slide_px=5.0):
    """前進的相機；角點（各向同性 0.3 px 雜訊）＋地面上兩條與行進方向平行的車道線。
    車道線上的點每一幀都沿著影像中線條的方向滑動 slide_px（同一條線上別的點看起來一樣）。"""
    rng = np.random.default_rng(seed)
    n_frames = 14
    poses = [se3.make(se3.so3_exp(np.array([0.0, 0.01 * i, 0.0])), np.array([0.0, 0.0, 0.5 * i])) for i in range(n_frames)]
    corners = np.c_[rng.uniform(-8, 8, 120), rng.uniform(-3, 0.5, 120), rng.uniform(8, 30, 120)]
    lz = rng.uniform(9, 30, 160)
    lines = np.c_[np.where(np.arange(160) % 2 == 0, -1.8, 1.8), np.full(160, 1.4), lz]
    pts = np.r_[corners, lines]
    is_line = np.r_[np.zeros(len(corners), bool), np.ones(len(lines), bool)]
    kpts, infos, ids = [], [], []
    for T in poses:
        uv, z = project(T, pts)
        uv2, _ = project(T, pts + np.array([0.0, 0.0, 0.5]))       # image direction of the lane line at each point
        d = uv2 - uv
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        vis = np.flatnonzero((z > 1) & (uv[:, 0] > 0) & (uv[:, 0] < 1440) & (uv[:, 1] > 0) & (uv[:, 1] < 928))
        obs = uv[vis] + rng.normal(0, 0.3, (len(vis), 2))
        lv = is_line[vis]
        obs[lv] += d[vis][lv] * rng.normal(0, slide_px, (int(lv.sum()), 1))
        theta = np.arctan2(d[vis][:, 1], d[vis][:, 0]) + np.pi / 2                 # gradient is across the line
        info = np.where(lv[:, None], aperture.info_from(theta, np.full(len(vis), 0.01)), np.array([[1.0, 0.0, 1.0]]))
        kpts.append(obs)
        infos.append(info)
        ids.append(vis)
    links = []
    for i in range(1, n_frames):
        _, ia, ib = np.intersect1d(ids[i - 1], ids[i], return_indices=True)
        links.append((i - 1, i, np.c_[ia, ib]))
    return poses, kpts, links, infos


def sim3_rmse(est, ref):
    a = np.array([T[:3, 3] for T in est]); b = np.array([T[:3, 3] for T in ref])
    ma, mb = a.mean(0), b.mean(0)
    U, S, Vt = np.linalg.svd((b - mb).T @ (a - ma) / len(a))
    D = np.diag([1, 1, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / ((a - ma) ** 2).sum() * len(a)
    return float(np.sqrt(np.mean(np.sum((s * (a - ma) @ R.T + mb - b) ** 2, axis=1))))


class ApertureTest(unittest.TestCase):
    def test_structure_tensor_direction(self):
        img = np.zeros((120, 200), np.float32)
        img[58:62, :] = 200.0                      # horizontal bright line
        img[10:40, 20:50] = 150.0                  # a square: its corner is a corner
        info, ratio, theta = aperture.structure_info(img, np.array([[100.0, 60.0], [20.0, 10.0]]))
        self.assertLess(ratio[0], 0.05)            # line: almost no information along it
        self.assertAlmostEqual(abs(np.sin(theta[0])), 1.0, places=2)   # gradient is vertical
        self.assertGreater(ratio[1], 0.3)          # corner: both directions
        # residual along the line is discounted, across the line is not
        e = aperture.whitened_error(np.array([[5.0, 0.0], [0.0, 5.0]]), np.repeat(info[:1], 2, 0))
        self.assertLess(e[0], 1.2)
        self.assertAlmostEqual(e[1], 5.0, delta=0.2)

    def test_quantize(self):
        rng = np.random.default_rng(0)
        info = aperture.info_from(rng.uniform(0, np.pi, 500), 10 ** rng.uniform(-2, 0, 500))
        level, reps = aperture.quantize(info)
        d = rng.normal(0, 3, (500, 2))
        e0, e1 = aperture.whitened_error(d, info), aperture.whitened_error(d, reps[level])
        self.assertLess(np.max(np.abs(e1 - e0) / np.maximum(e0, 1e-6)), 0.35)
        self.assertLess(len(reps), 36 * 21 + 1)

    def test_ba_with_sliding_line_features(self):
        import gtsam
        errs = {}
        for seed in range(3):
            poses, kpts, links, infos = line_scene(seed)
            rng = np.random.default_rng(10 + seed)
            noisy = [poses[0]] + [se3.left_update(T, np.r_[rng.normal(0, 0.02, 3), rng.normal(0, 0.003, 3)]) for T in poses[1:]]
            loose = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.05] * 3 + [0.2] * 3))
            between = [(i - 1, i, se3.inv(noisy[i - 1]) @ noisy[i], loose) for i in range(1, len(poses))]
            for name, cfg in (('iso', CFG), ('aperture', dict(CFG, aperture=dict(enabled=True, max_ratio=10.0)))):
                out, info = bundle.run(K, noisy, kpts, links, between, cfg, log=lambda *_: None, aniso=infos)
                self.assertEqual(info['status'], 'ok')
                errs.setdefault(name, []).append(sim3_rmse(out, poses))
        iso, ap = np.mean(errs['iso']), np.mean(errs['aperture'])
        self.assertLess(ap, 0.7 * iso, errs)


if __name__ == '__main__':
    unittest.main()
