"""Physical checks for static-camera reporting. No dataset required."""
import unittest

import numpy as np

from mot.car_geometry import car_center, exit_covariance, exit_depth
from mot.tracker import OnlineTracker, _FrameEstimate
from mot.lift import _fusion, LiftParams
from mot.pipeline import variant


class CarGeometryTest(unittest.TestCase):
    K = np.array([[1000., 0., 720.], [0., 1000., 464.], [0., 0., 1.]])
    T = np.array([[0., -1., 0., 0.], [0., 0., -1., 0.], [1., 0., 0., 0.], [0., 0., 0., 1.]])
    full = (500., 400., 820., 550.)

    def estimate(self, mode, z, v=(5., 5.), box=None, hist=(), sigma=.1, share=1.):
        cfg = variant('t1_18e')
        cfg.tracker.car_geometry = mode
        return car_center(np.array(z, float), box or self.full, hist, np.array(v), np.eye(2)*sigma**2,
                          self.T, self.K, np.zeros(5), share, cfg.tracker)

    def test_variants(self):
        self.assertEqual(variant('t1_18e').tracker.car_geometry, '')
        for s, mode in zip('abcd', ('perspective', 'face', 'entry', 'all')):
            self.assertEqual(variant('t1_19'+s).tracker.car_geometry, mode)
        with self.assertRaises(ValueError):
            variant('car_geometry=all')

    def test_true_center_beats_projected_extrema_midpoint(self):
        # Known oblique footprint at x=15: near and far corners have different scales.
        x = 15.
        y = np.array([-2.1, -2.1, 2.1, 2.1])
        dx = np.array([-.9, .9, -.9, .9])
        slopes = (y + dx) / np.sqrt(2) / (x + (y - dx) / np.sqrt(2))
        z = np.array([x, x*(slopes.max() + slopes.min())/2, 0.])
        new = self.estimate('perspective', z)
        self.assertLess(abs(new[1]), .1 * abs(z[1]))
        np.testing.assert_allclose(new, self.estimate('perspective', z, (-5., -5.)))
        self.assertEqual(new[0], x)

    def test_face_only_affects_net_and_vanishes_on_axes(self):
        z = [20., 0., 0.]
        for v in [(4., 0.), (0., 4.)]:
            np.testing.assert_allclose(self.estimate('face', z, v), z)
        np.testing.assert_allclose(self.estimate('face', z, share=0.), z)
        self.assertAlmostEqual(self.estimate('face', z, share=.5)[0], 20. - .45/np.sqrt(2))

    def test_consensus_outlier_has_no_share(self):
        weights = {}
        _fusion(dict(ground=20., height=20., net=50.), 'Car', LiftParams(consensus_k=1.), shares=weights)
        self.assertNotIn('net', weights)
        self.assertAlmostEqual(sum(weights.values()), 1.)

    def test_unreliable_heading_and_crop_do_nothing(self):
        z = [15., 4., 0.]
        for kw in [dict(sigma=5.), dict(v=(0., .1)), dict(box=(30., 0., 130., 85.)),
                   dict(box=(0., 300., 30., 540.))]:
            np.testing.assert_allclose(self.estimate('all', z, **kw), z)

    def test_entry_sign_both_borders_and_exit_guard(self):
        for sign in [-1, 1]:
            def box(w):
                return (0., 400., w, 510.) if sign == 1 else (1440.-w, 400., 1440., 510.)
            hist = [(0, 0, 0, 0, None, box(w)[0], box(w)[2], 0.) for w in (40., 60.)]
            z = [20., 12.*sign, 0.]
            new = self.estimate('entry', z, box=box(80.), hist=hist)
            self.assertGreater(sign*(new[1]-z[1]), 0.)
            self.assertEqual(new[0], z[0])
            np.testing.assert_allclose(self.estimate('all', z, box=box(20.), hist=hist[::-1]), z)

    def test_exit_uncertainty_requires_recent_outward_motion(self):
        cfg = variant('t1_19f').tracker
        hist = [(0, u, 90., 20., None, u-80, u+80, 0., i) for i,u in enumerate([1210., 1250., 1290.])]
        def noise(w, h=hist, age=3):
            return exit_covariance(np.array([20., -12., 0.]), (1440.-w,400.,1440.,500.),
                                   h, age, 1440, 928, cfg)
        self.assertIsNone(noise(100, hist[:2]))
        self.assertIsNone(noise(100, hist[::-1]))
        self.assertIsNone(noise(100, age=20))
        self.assertTrue(np.all(np.linalg.eigvalsh(noise(100)) >= -1e-10))
        self.assertGreater(np.trace(noise(60)), np.trace(noise(120)))

    def test_entry_cannot_restart_after_a_complete_box(self):
        def simulate(v):
            tracker = OnlineTracker(variant(v).tracker)
            for i, (l,r) in enumerate([(8.,148.), (0.,130.), (0.,100.), (0.,110.), (0.,120.)]):
                p = np.array([20., 20.*(720.-(l+r)/2)/1000., 0.])
                det = ('Car', p, .99, np.eye(3), (l,400.,r,500.))
                tracker.step(i*100000000, np.eye(4), [det], cam=(self.T,self.K,np.zeros(5)),
                             capture_ts_ns=i*100000000, car_net_weights=[.5])
            self.assertEqual(len(tracker.tracks), 1)
            return tracker.tracks[0]
        a,b,c = map(simulate, ('t1_18e', 't1_19e', 't1_19c'))
        self.assertTrue(b.seen_full_width)
        np.testing.assert_array_equal(b.report.x, a.report.x)
        np.testing.assert_array_equal(c.x, a.x)
        self.assertGreater(np.linalg.norm(c.report.x-a.report.x), .01)

    def test_exit_depth_keeps_bearing_and_expires(self):
        cfg = variant('t1_19h').tracker
        report = _FrameEstimate(np.array([20., -11., 0., -2., -5.]), .1*np.eye(5))
        full = (0., 0, 0, 0, None, 1180., 1390., 0.)
        cut = (0., 0, 0, 0, None, 1280., 1440., 0.)
        def step(ts, s, fresh=True):
            return exit_depth(report, s, ts, self.T, 1440, cfg, fresh=fresh)
        step(0, full)
        step(100000000, full, False)
        self.assertEqual(report.full_view[0], 0)
        report.x[:3] = [20.5,-13.,-.5]
        before = report.x.copy()
        result = step(400000000, cut)
        self.assertLess(result[0], before[0])
        np.testing.assert_allclose(result/result[0], before[:3]/before[0])
        np.testing.assert_array_equal(report.x, before)
        np.testing.assert_array_equal(step(1050000000, cut), before[:3])
        report.x[4] = 5.
        step(1100000000, full)
        np.testing.assert_array_equal(step(1200000000, cut), before[:3])

