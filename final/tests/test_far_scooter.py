"""High-score birth, causal continuation and fan projection checks."""
from types import SimpleNamespace
import unittest

import numpy as np

from mot.pipeline import variant
from mot.road_grid import RoadGrid
from mot.tracker import OnlineTracker
from scripts.fan_bev import warp_ground


class FarScooterTests(unittest.TestCase):
    def setUp(self):
        self.c = SimpleNamespace(width=1440, height=928, D=np.zeros(5),
                                 K=np.array([[1000., 0., 720.], [0., 1000., 464.], [0., 0., 1.]]),
                                 T_cam_ego=np.array([[0., -1., 0., 0.], [0., 0., -1., 0.],
                                                     [1., 0., 0., 0.], [0., 0., 0., 1.]]))

    def simulate(self, version, scores, rider=True, height=40, cls='Scooter', shift=0, dup=-1):
        tracker = OnlineTracker(variant('t1_'+version).tracker)
        for i, score in enumerate(scores):
            l = 710. + (shift if i else 0.)
            det = (cls, np.array([40., 0., -1.]), score, np.eye(3),
                   (l, 470., l+20., 470.+height), bool(rider or not i))
            tracker.step(i*100000000, np.eye(4), [det] if score else [],
                         cam=(self.c.T_cam_ego, self.c.K, self.c.D),
                         capture_ts_ns=i*100000000, duplicate=i == dup)
        return [t.hits for t in tracker.tracks]

    def test_birth_and_second_hit(self):
        self.assertEqual(self.simulate('32b', [.3, .3, .3]), [])
        self.assertEqual(self.simulate('30e', [.8, .3]), [1])
        self.assertEqual(self.simulate('32a', [.8, .3, .3]), [2])
        self.assertEqual(self.simulate('32a', [.8, .3, .8]), [3])
        self.assertEqual(self.simulate('32b', [.8, .3, .3]), [3])

    def test_guards(self):
        for kw in [dict(rider=False), dict(cls='Car'), dict(height=80), dict(dup=1), dict(shift=80)]:
            self.assertEqual(self.simulate('32b', [.8, .3], **kw), [1])
        self.assertEqual(self.simulate('32b', [.8, .1]), [1])
        self.assertFalse(self.simulate('32b', [.8, 0., .3]))
        with self.assertRaises(ValueError):
            variant('scooter_bridge=unknown')

    def test_low_score_history_needs_motion_and_resets(self):
        t = OnlineTracker(variant('t1_32c').tracker)
        def weak(i, *xs):
            return t._weak_births(i*100000000, list(range(len(xs))),
                                  [(x, 400., x+16., 440.) for x in xs])
        self.assertEqual([weak(i, 300+5*i) for i in range(3)], [[], [], [0]])
        self.assertEqual([weak(i, 300) for i in range(3, 7)], [[], [], [], []])
        self.assertEqual(weak(7, 304, 305), [])
        self.assertEqual(weak(8, 309), [])
        self.assertEqual(weak(9, 314), [])
        t.reset()
        self.assertEqual(weak(10, 319), [])
        self.assertEqual(weak(11, 324), [])
        self.assertEqual(weak(15, 329), [])

    def test_ground_warp_and_left_axis(self):
        g = RoadGrid(self.c, self.c.T_cam_ego[:3, 2], 1.77)
        frame = np.zeros((928, 1440, 3), np.uint8)
        frame[:, :720, 2] = 255
        image = warp_ground(frame, g, extent=(0, 40, -20, 20), ppm=5)
        self.assertEqual(image.shape, (200, 200, 3))
        np.testing.assert_array_equal(image[125, 100], [255, 0, 0])
        np.testing.assert_array_equal(image[75, 100], [0, 0, 0])
        np.testing.assert_array_equal(image[125, 5], [237, 241, 244])

