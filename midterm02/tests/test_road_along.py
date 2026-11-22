"""P3 road-surface along measurement: synthetic check.

A textured flat road is rendered from two passes driving in opposite directions (pass b 3 m to the side).
Measuring with pass b's poses displaced by delta along its heading must return a correction of -delta;
a texture made only of longitudinal stripes carries no along information and must be rejected by the gate.
"""
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import road_along as ra  # noqa: E402

W, H = 1440, 928
K = np.array([[1040.0, 0, 720.0], [0, 1038.0, 464.0], [0, 0, 1]])
CAM_H = 1.5
APPROACH = 12
STEP = 1.5   # 18 m of approach per pass, so both passes see the same road around the midpoint


def texture(kind, seed=0):
    """Road texture on a 0.02 m grid over x in [-12, 12], z in [-30, 30] (world, y = CAM_H is the road)."""
    rng = np.random.default_rng(seed)
    xs, zs = np.arange(-12, 12, 0.02), np.arange(-30, 30, 0.02)
    X, Z = np.meshgrid(xs, zs)
    tex = np.full(X.shape, 0.4, np.float32)
    if kind == 'blobs':
        for _ in range(250):   # patches, manholes, dash ends: structure in both directions
            cx, cz, r = rng.uniform(-10, 10), rng.uniform(-28, 28), rng.uniform(0.15, 0.6)
            tex += rng.uniform(-0.25, 0.25) * np.exp(-((X - cx) ** 2 + (Z - cz) ** 2) / (2 * r * r))
    for x0 in (-1.6, 1.6):     # continuous longitudinal lane lines
        tex[np.abs(X - x0) < 0.08] = 0.9
    return np.clip(tex, 0, 1), xs, zs


def render(T, tex, xs, zs):
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ T[:3, :3].T
    t = np.where(d[..., 1] > 1e-6, (CAM_H - T[1, 3]) / np.maximum(d[..., 1], 1e-6), np.nan)
    P = T[:3, 3] + t[..., None] * d
    mx = ((P[..., 0] - xs[0]) / 0.02).astype(np.float32)
    mz = ((P[..., 2] - zs[0]) / 0.02).astype(np.float32)
    img = cv2.remap(tex, np.nan_to_num(mx, nan=-1), np.nan_to_num(mz, nan=-1), cv2.INTER_LINEAR, borderValue=0.2)
    img[~np.isfinite(t)] = 0.8   # sky
    return (img * 255).astype(np.uint8)


def poses():
    """Pass a: frames 0..APPROACH driving +z, reaching z=0. Pass b: frames APPROACH+1..2*APPROACH+1 driving -z at x=3."""
    T = []
    for k in range(APPROACH + 1):
        M = np.eye(4); M[:3, 3] = [0, 0, -STEP * (APPROACH - k)]
        T.append(M)
    Rb = np.diag([-1.0, 1.0, -1.0])   # 180 deg about the vertical axis
    for k in range(APPROACH + 1):
        M = np.eye(4); M[:3, :3] = Rb; M[:3, 3] = [3.0, 0, STEP * (APPROACH - k)]
        T.append(M)
    return np.array(T)


def ground_cloud(T):
    def cloud(i, max_depth):
        # dense enough for the road mask (road_along-2 needs >= 3 points per 0.25 cell)
        g = np.stack(np.meshgrid(np.arange(-6, 6, 0.1), np.arange(2, max_depth, 0.1)), -1).reshape(-1, 2)
        Pc = np.c_[g[:, 0], np.full(len(g), CAM_H), g[:, 1]]
        return Pc @ T[i, :3, :3].T + T[i, :3, 3]
    return cloud


class RoadAlongTest(unittest.TestCase):
    def measure(self, kind, delta):
        T = poses()
        tex, xs, zs = texture(kind)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'images').mkdir()
            ts = ['%d' % (1000 + i) for i in range(len(T))]
            for i, M in enumerate(T):
                cv2.imwrite(str(Path(tmp) / 'images' / ('%s.jpg' % ts[i])), render(M, tex, xs, zs), [cv2.IMWRITE_JPEG_QUALITY, 95])
            Tm = T.copy()
            b = 2 * APPROACH + 1
            for i in range(APPROACH + 1, b + 1):   # displace pass b along its own heading (world -z)
                Tm[i, :3, 3] += delta * Tm[i, :3, 2]
            ra.Ctx.T, ra.Ctx.ts, ra.Ctx.data, ra.Ctx.Kc, ra.Ctx.dist = Tm, ts, Path(tmp), K, np.zeros(5)
            ra.Ctx.cloud, ra.Ctx.approach, ra.Ctx.up = ground_cloud(Tm), APPROACH, np.array([0, -1.0, 0])
            return ra.measure((APPROACH, b))

    def test_recovers_along_shift(self):
        for delta in (0.0, 0.7, -0.4):
            m = self.measure('blobs', delta)
            self.assertIsNotNone(m)
            self.assertTrue(m['accepted'], m)
            self.assertAlmostEqual(m['along'], -delta, delta=0.05)
            self.assertAlmostEqual(m['lateral'], 0.0, delta=0.05)

    def test_longitudinal_lines_only_are_rejected(self):
        m = self.measure('lines', 0.5)
        self.assertTrue(m is None or not m['accepted'], m)


if __name__ == '__main__':
    unittest.main()
