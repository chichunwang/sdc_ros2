"""Synthetic metric road tests, independent of contest images and GT."""
from types import SimpleNamespace
import unittest

import numpy as np

from mot.metric_surface import CLEARANCE, MetricSurface
from mot.pipeline import variant
from mot.tracker import OnlineTracker


def camera():
    return SimpleNamespace(
        K=np.array([[1000., 0., 720.], [0., 1000., 464.], [0., 0., 1.]]),
        D=np.zeros(5), width=1440, height=928,
        T_cam_ego=np.array([[0., -1., 0., .1], [0., 0., -1., -.11],
                            [1., 0., 0., -.1], [0., 0., 0., 1.]]))


def ramp(grade, scale):
    # A level road out to 9 m and then a constant grade. Solve ray intersection exactly.
    dy = (np.arange(464)*2 + .5 - 464)/1000
    z = np.where(dy >= CLEARANCE/9, CLEARANCE/np.maximum(dy, .001),
                 (CLEARANCE+9*grade)/np.maximum(dy+grade, .001))
    depth = np.repeat(z[:, None], 720, axis=1)*scale
    return np.uint8(depth > 70), depth


class MetricTest(unittest.TestCase):
    def test_heading_share_uses_original_indices_and_is_reporting_only(self):
        def simulate(weight):
            tracker = OnlineTracker(variant('t1_31f').tracker)
            tracker._heading_shift = lambda tr, z, cam: z + np.array([.5, 0., 0.])
            c = camera()
            for i in range(5):
                box = (640., 400., 800., 500.)
                point = np.array([20., 0., -1.])
                dets = [('Car', point, score, np.eye(3), box) for score in (0., .99)]
                tracker.step(i*100000000, np.eye(4), dets, cam=(c.T_cam_ego, c.K, c.D),
                             capture_ts_ns=i*100000000, heading_weights=[1., weight])
            return tracker.tracks[0]
        a, b = simulate(0.), simulate(1.)
        np.testing.assert_array_equal(a.x, b.x)
        self.assertGreater(b.report.x[0]-a.report.x[0], .2)
        with self.assertRaises(ValueError):
            variant('heading_cues=surface')

    def test_configuration(self):
        self.assertFalse(variant('t1_30e').metric_grid)
        for a, mode in zip('abcde', ['height', 'profile', 'local', 'verified', 'uncertainty']):
            self.assertEqual(variant('t1_31'+a).metric_grid, mode)
        with self.assertRaises(ValueError):
            variant('metric_grid=profile')
        with self.assertRaises(ValueError):
            variant('metric_grid=other')

    def test_clearance_and_fail_closed(self):
        g = MetricSurface(camera(), None, 'height')
        self.assertAlmostEqual(g.distance, CLEARANCE)
        box = [700, 460, 740, 564]
        self.assertAlmostEqual(g.delta(box, 1.83, 3), (CLEARANCE-1.72)*10.)
        self.assertEqual(g.delta([0, 460, 740, 564], 1.83, 3), 0.)
        self.assertEqual(g.delta([700, 460, 740, 927], 1.83, 3), 0.)
        self.assertTrue(np.isnan(g.ground([[720, 400]])).all())
        g = MetricSurface(camera(), None, 'profile')
        for labels, depth in [(None, None), (np.ones((40, 50)), np.zeros((40, 50))),
                              (np.zeros((60, 60)), np.full((60, 60), np.nan))]:
            g.observe(labels, depth)
            self.assertFalse(g.ready)
            self.assertEqual(g.delta(box, 1.83, 3), 0.)

    def test_metric_ramp_and_scale_invariance(self):
        for grade in [-.006, .006]:
            for scale in [.87, 1.25]:
                g = MetricSurface(camera(), None, 'profile')
                g.observe(*ramp(grade, scale))
                self.assertTrue(g.ready)
                z = np.array([11., 16., 23., 31.])
                uv = np.column_stack((np.full(len(z), 720.), 464+1000*(CLEARANCE-grade*(z-9))/z))
                point = g.ground(uv)
                self.assertLess(np.mean(abs(point[:, 0]-g.camera[0]-z)), .32)
                np.testing.assert_allclose(g.surface(point[:, :2]), point, atol=1e-5)
                np.testing.assert_allclose(g.project(point), uv, atol=1e-5)

    def test_slope_requires_both_cues_and_cannot_overshoot(self):
        g = MetricSurface(camera(), None, 'verified')
        g.observe(*ramp(.006, 1.))
        box = [700, 450, 740, 544]
        h = CLEARANCE-g.camera[2]
        for net in [np.nan, 23.]:
            self.assertEqual(g.delta(box, h, 3, dict(ground=22., height=21., net=net)), 0.)
        self.assertAlmostEqual(g.delta(box, h, 3, dict(ground=22., height=21., net=21.9)), -.1)
        self.assertGreater(g.variance(40.), g.variance(10.))

    def test_history_is_explicit_and_independent(self):
        a, b, fresh = [MetricSurface(camera(), None, 'local') for _ in range(3)]
        a.observe(*ramp(.006, 1.))
        frozen = a.cells.copy()
        b.observe(*ramp(-.006, 1.), previous=a)
        fresh.observe(*ramp(-.006, 1.))
        np.testing.assert_array_equal(frozen, a.cells)
        self.assertGreater(b.relief([[20, 0]])[0], 0.)
        self.assertLess(fresh.relief([[20, 0]])[0], 0.)
        np.testing.assert_array_equal(fresh.relief([[80, 0], [20, 25]]), 0.)

