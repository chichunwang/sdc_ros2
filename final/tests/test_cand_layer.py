"""cand_mode (Scooter candidate layer): weak rider boxes below low_score create a track only after cand_n linked
exposures, nothing is written for the earlier frames, boxes a track took are never candidates, off = no candidates,
online prefix property."""
import unittest

import numpy as np

from mot.geometry import make_T, yaw_matrix
from mot.tracker import OnlineTracker, TrackerConfig

DT = 0.1
K = np.array([[1000.0, 0, 720], [0, 1000.0, 464], [0, 0, 1]])
T_CAM_EGO = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)   # x fwd -> z cam
CAM = (T_CAM_EGO, K, np.zeros(5))


def box(p):
    u = 720 - 1000 * p[1] / p[0]
    v = 464 + 1000 * (-p[2]) / p[0]
    h, w = 1000 * 1.6 / p[0], 1000 * 0.7 / p[0]
    return (u - w / 2, v - h / 2, u + w / 2, v + h / 2)


def run(cfg, objects, n):
    """objects(t) -> list of (xyz_ego, score). Static ego."""
    tr = OnlineTracker(cfg)
    T = make_T(yaw_matrix(0.0), [0.0, 0.0, 0.0])
    outs = []
    for k in range(n):
        t = k * DT
        dets = [('Scooter', p, s, None, box(p), True, 1.0, None) for p, s in objects(t)]
        outs.append(tr.step(int(t * 1e9), T, dets, cam=CAM))
    return outs, tr


def cfg(**kw):
    return TrackerConfig(assoc='iou', layer_trace=True, **kw)


def rider(t):          # a rider moving away along the lane at 5 m/s: below low_score first, then a low box
    return [(np.array([20.0 + 5.0 * t, -1.0, 0.0]), 0.15 if t < 0.35 else 0.3)]


class CandLayerTest(unittest.TestCase):
    def test_off_weak_boxes_never_track(self):
        outs, tr = run(cfg(), rider, 30)
        self.assertEqual(sum(len(o) for o in outs), 0)
        self.assertEqual(tr.tracks, [])

    def test_promote_after_cand_n_exposures(self):
        outs, tr = run(cfg(cand_mode='promote', cand_n=3), rider, 30)
        self.assertEqual(outs[0], [])
        self.assertEqual(outs[1], [])
        self.assertEqual(len(tr.tracks), 1)
        self.assertTrue(tr.tracks[0].weak_born)
        self.assertGreater(sum(len(o) for o in outs), 10)
        self.assertEqual(len({o[0] for f in outs for o in f}), 1)

    def test_taken_box_is_not_a_candidate(self):
        both = lambda t: [(np.array([20.0 + 5.0 * t, -1.0, 0.0]), 0.9), (np.array([20.0 + 5.0 * t, -1.0, 0.0]), 0.15)]
        outs, tr = run(cfg(cand_mode='promote'), both, 20)
        self.assertEqual(len(tr.tracks), 1)
        self.assertFalse(tr.tracks[0].weak_born)

    def test_online_prefix_property(self):
        c = cfg(cand_mode='promote', cand_release='frame')
        full, _ = run(c, rider, 30)
        part, _ = run(c, rider, 12)
        self.assertEqual(full[:12], part)


if __name__ == '__main__':
    unittest.main()
