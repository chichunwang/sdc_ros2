"""P4/F5 (scripts/opp_mast3r.py): synthetic checks without MASt3R.

Two passes drive the same straight street in opposite directions (pass b 3 m to the side, facing pass a,
15 m ahead). Facade/parked-car points on both sides are projected into a±3, a±6 and b±3, b±6.
- measure: with pass b displaced by +delta along the street, the two-group mini-BA must return -delta
  (and ~0 lateral/vertical); the formal sd must be small.
- edges: the a->b relative-pose edge must equal the true relative pose (in the poses' own units).
- cross_tracks: each pair adds one new track per point (no conflicts), raw = forward distortion of the stored pixel.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'vslam'))

import opp_mast3r as om  # noqa: E402

K = np.array([[1040.0, 0, 720.0], [0, 1038.0, 455.0], [0, 0, 1]])
STEP = 0.5          # metres per frame
N = 400


def pose(R, c):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, c
    return T


def scene(delta=0.0, unit=1.0):
    """World: x right, y down, z forward (along the street). Pass A frames 0..199 drive +z in lane x=0;
    pass B frames 200..399 drive -z in lane x=3. Pass B is shifted by delta along +z (the error to recover).
    Returns poses (N,4,4) in 'unit' (pose units = metres / unit), frame a, frame b and the 3D points."""
    T = np.zeros((N, 4, 4))
    Rb = np.diag([-1.0, 1.0, -1.0])               # yaw 180 deg
    for i in range(200):
        T[i] = pose(np.eye(3), np.array([0.0, 0.0, i * STEP]))
    for k in range(200):
        z = (199 - k) * STEP                       # frame 200 at z = 99.5 ... frame 399 at z = 0
        T[200 + k] = pose(Rb, np.array([3.0, 0.0, z + delta]))
    a = 60                                         # z = 30 m
    b = 200 + int(round((99.5 - 45.0) / STEP))     # pass B at z = 45 m: 15 m ahead of a, facing it
    # both cameras see only the diamond between them (|x| < 0.7 dz from each): road surface, parked cars, canopy
    rng = np.random.default_rng(0)
    m = 1500
    kind = rng.integers(0, 3, m)
    x = np.where(kind == 1, rng.choice([-1.8, 4.8], m), rng.uniform(-1.5, 4.5, m))
    y = np.select([kind == 0, kind == 1], [np.full(m, 1.5), rng.uniform(0.3, 1.4, m)], rng.uniform(-4.0, -2.0, m))
    X = np.c_[x, y, rng.uniform(34, 41, m)]
    T[:, :3, 3] /= unit
    return T, a, b, X / unit


def observe(T, X, frames, unit):
    obs, have = {}, {}
    for f in frames:
        Rcw = T[f, :3, :3].T
        uv, z = om.proj(K, Rcw, -Rcw @ T[f, :3, 3], X)
        ok = (z > 0.5) & (uv[:, 0] > 8) & (uv[:, 0] < 1432) & (uv[:, 1] > 8) & (uv[:, 1] < om.HOOD_ROW)
        obs[f], have[f] = uv + np.random.default_rng(f).normal(0, 0.5, uv.shape), ok
    return obs, have


class OppMast3rTest(unittest.TestCase):
    def _pairs(self, delta, unit=1.0):
        T_true, a, b, X = scene(0.0, unit)
        T_est, _, _, _ = scene(delta, unit)
        frames = [a] + [a + k for k in om.OFFS] + [b] + [b + k for k in om.OFFS]
        obs, have = observe(T_true, X, frames, unit)
        both = have[a] & have[b]
        obs = {f: v[both] for f, v in obs.items()}
        have = {f: v[both] for f, v in have.items()}
        have[a][:] = True
        have[b][:] = True
        return T_true, T_est, a, b, obs, have

    def test_measure_recovers_along(self):
        for delta in (0.0, 0.4, -0.7):
            T_true, T_est, a, b, obs, have = self._pairs(delta)
            sol = om.mini_ba(K, T_est, a, b, obs, have)
            self.assertIsNotNone(sol)
            dt = sol['x'][3:6]
            self.assertAlmostEqual(dt[2], -delta, delta=0.02)        # along (+z)
            self.assertLess(abs(dt[0]), 0.02)
            self.assertLess(abs(dt[1]), 0.02)
            self.assertLess(np.sqrt(sol['cov'][5, 5]), 0.02)
            self.assertLess(sol['med_px_b'], 1.0)

    def test_edges_units(self):
        unit = 2.5                                                    # poses not in metres
        T_true, T_est, a, b, obs, have = self._pairs(0.5, unit)
        tracks = dict(pairs=[dict(a=a, b=b, obs={f: v.astype(np.float32) for f, v in obs.items()}, have=have,
                                  conf={f: np.full(len(v), 5.0, np.float32) for f, v in obs.items()})])
        route_m = np.linalg.norm(np.diff(T_est[:, :3, 3], axis=0), axis=1).sum() * unit   # synthetic route in metres
        saved, om.ROUTE_M = om.ROUTE_M, route_m
        try:
            rows, sc = om.measure(T_est, tracks, K, jobs=1)
        finally:
            om.ROUTE_M = saved
        self.assertAlmostEqual(sc, unit, places=6)
        self.assertTrue(rows[0]['accepted'])
        # measured in route-scaled metres: the pose units are rescaled so that the route is 2.1 km
        self.assertAlmostEqual(rows[0]['along'], -0.5 / unit * sc, delta=0.02 * sc / unit + 0.02)
        (ea, eb, Z, sig), = om.edges(T_est, rows, sc)
        Z_true = np.linalg.inv(T_true[a]) @ T_true[b]
        self.assertLess(np.abs(Z[:3, 3] - Z_true[:3, 3]).max(), 0.02 / unit)
        self.assertLess(np.abs(Z[:3, :3] - Z_true[:3, :3]).max(), 1e-3)
        self.assertEqual(sig.shape, (6,))
        self.assertTrue(np.all(sig[3:] >= om.SIGMA_FLOOR[3] / sc - 1e-12))

    def test_cross_tracks(self):
        T_true, T_est, a, b, obs, have = self._pairs(0.0)
        dist = np.array([-0.05, 0.08, 0, 0, 0])
        tracks = dict(meta=dict(K=K.tolist(), dist=dist.tolist()),
                      pairs=[dict(a=a, b=b, obs={f: v.astype(np.float32) for f, v in obs.items()}, have=have,
                                  conf={f: np.full(len(v), 5.0, np.float32) for f, v in obs.items()})])
        kpts0 = [np.zeros((2, 2)) for _ in range(N)]                  # two existing features per frame
        kp, links, info = om.cross_tracks(tracks, kpts0, [])
        from gslam import bundle
        ot, of, ofe, nt = bundle.build_tracks([len(k) for k in kp], links, 3, resolve=False)
        self.assertEqual(nt, len(obs[a]))                            # one track per cross match, none dropped
        self.assertEqual(len(ot), sum(int(h.sum()) for h in have.values()))
        self.assertTrue(np.all(ofe >= 2))                            # new features appended after the existing ones
        f0 = a + 3
        raw = kp[f0][2:]
        self.assertLess(np.abs(raw - om.distort(obs[f0][have[f0]].astype(np.float32).astype(np.float64), K, dist)).max(), 1e-6)


if __name__ == '__main__':
    unittest.main()
