"""Contact model invariants and causal image tests."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from mot.contact import Contact, ContactEstimator, LocalRoad, contact_cover, motion_bottom, shared_variance
from mot.lift import contact_cues, depth_cues
from mot.pipeline import variant
from mot.tracker import _assign_with_unmatched, _contact_costs


class ContactTest(unittest.TestCase):
    def setUp(self):
        t = np.eye(4)
        t[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
        self.cal = SimpleNamespace(K=np.array([[400., 0., 160.], [0., 400., 120.], [0., 0., 1.]]),
                                   T_cam_ego=t, D=np.zeros(5), width=320, height=240)
        self.box = [120., 110., 200., 160.]
        self.objs = [('Car', .8, self.box, 2, False)]
        self.frame = SimpleNamespace(duplicate=False, image_path='fake', calib=self.cal)
        self.bg = np.full((240, 320), 85, np.uint8)
        self.plane = SimpleNamespace(background=cv2.cvtColor(self.bg, cv2.COLOR_GRAY2BGR))
        self.raw = np.array([[120, 110, 200, 160, .8, 2]], float)
        self.p = variant('t1_14a').lift_static

    def test_opt_in(self):
        self.assertFalse(variant('t1_14a').contact)
        for letter, mode in zip('abcd', ['ground', 'shared', 'flow', 'local']):
            self.assertEqual(variant('t1_18'+letter).contact, mode)
        for s in ('contact=shared', 'contact=bad', 'seg=m2f_cs+contact=ground'):
            with self.assertRaises(ValueError):
                variant(s)

    def test_shared_bound(self):
        j = np.array([.04, .03])
        d = shared_variance(dict(zip(('ground', 'height'), j)), 2.)
        diff = np.diag(list(d.values())) - 4. * np.outer(j, j)
        self.assertGreaterEqual(np.linalg.eigvalsh(diff).min(), -1e-12)

    def test_competing_contact_preserves_the_consistent_box(self):
        costs = np.array([[.50, .75], [.65, np.inf]])
        self.assertEqual(_assign_with_unmatched(costs, .5), [(0, 1), (1, 0)])
        boxes = [[50, 60, 100, 120], [30, 60, 75, 105]]
        _contact_costs(costs, boxes, boxes, [True, True], .05)
        self.assertEqual(_assign_with_unmatched(costs, .5), [(0, 0)])
        self.assertGreater(costs[0, 1], .75)
        self.assertTrue(np.isinf(costs[1, 1]))

    def test_isolated_contact_is_unchanged(self):
        costs = np.array([[.2], [.5]])
        boxes = [[0, 0, 20, 70], [0, 0, 20, 50]]
        _contact_costs(costs, boxes, [boxes[1]], [True, False], .05)
        np.testing.assert_array_equal(costs, [[.2], [.5]])

    def test_one_track_two_riders(self):
        costs = np.array([[.4, .55]])
        boxes = [[10, 40, 65, 90], [35, 40, 95, 100]]
        _contact_costs(costs, [[15, 40, 75, 100]], boxes, [True], .05)
        self.assertEqual(_assign_with_unmatched(costs, .5), [(0, 1)])

    def test_geometry_and_variance(self):
        for mode in ('ground', 'shared'):
            extra = {'net': .1}
            cues, box, diag = contact_cues(self.cal, 'Car', self.box, self.p, Contact(sigma_px=2.),
                                           mode, 25., np.nan, extra)
            self.assertEqual(cues['ground'], depth_cues(self.cal, 'Car', self.box, 25., self.p)['ground'])
            self.assertAlmostEqual(diag['gz'], -self.p.geom['Car'].h_ground)
            self.assertAlmostEqual(diag['gy'], 0.)
            self.assertEqual(extra['net'], .1)
            self.assertGreater(extra['ground'], 0.)
            self.assertEqual('height' in extra, mode == 'shared')
        shifted, _, _ = contact_cues(self.cal, 'Car', self.box, self.p, Contact(shift_px=2.), 'flow', 25., np.nan, {})
        self.assertLess(shifted['ground'], cues['ground'])
        self.assertLess(shifted['height'], cues['height'])
        self.assertEqual(self.box[-1], 160.)

    def test_occluder_union(self):
        raw = np.array([[140., 125, 170, 180, .8, 0], [160, 130, 180, 190, .6, 2]])
        self.assertEqual(contact_cover(self.box, raw), 1.)
        self.assertEqual(contact_cover(self.box, self.raw), 0.)

    def test_background_evidence_and_duplicate(self):
        e = ContactEstimator('shared')
        image = self.bg.copy()
        with patch('mot.contact.cv2.imread', return_value=image) as read:
            e.begin(self.frame, self.plane, np.ones_like(image), True)
            self.assertEqual(e.observe(self.objs, self.raw, self.cal, 3)[0].risk, 0.)
            image[115:170, 130:190] = 200
            e.begin(self.frame, self.plane, np.ones_like(image), True)
            first = e.observe(self.objs, self.raw, self.cal, 3)
            self.assertGreater(first[0].risk, .9)
            self.frame.duplicate = True
            e.begin(self.frame, self.plane, np.ones_like(image), True)
            self.assertEqual(first, e.observe(self.objs, self.raw, self.cal, 3))
            self.assertEqual([None], e.observe([('Car', .9, [60, 30, 110, 80], 2, False)], self.raw, self.cal, 3))
            self.assertEqual(read.call_count, 2)

    def test_sparse_flow(self):
        old = np.random.default_rng(2).integers(0, 255, self.bg.shape, dtype=np.uint8)
        cur = np.roll(old, 3, axis=0)
        self.assertAlmostEqual(motion_bottom(old, cur, self.box, [120, 113, 200, 159]), 4., delta=.3)
        self.assertEqual(motion_bottom(self.bg, cur, self.box, self.box), 0.)

    def test_flow_needs_a_reliable_anchor(self):
        e = ContactEstimator('flow')
        other = np.array([[135., 145., 185., 190., .8, 0]])
        with patch('mot.contact.cv2.imread', return_value=self.bg), patch('mot.contact.motion_bottom', return_value=6.):
            for road, expected in [(False, 0.), (True, 0.), (False, 2.5), (False, 0.)]:
                e.begin(self.frame, self.plane, self.bg*0 if road else self.bg, False)
                c = e.observe(self.objs, other, self.cal, 3)[0]
                self.assertAlmostEqual(c.shift_px, expected)

    def test_local_support(self):
        self.plane.normal = lambda: np.array([0., -1., 0.])
        self.plane.info = dict(bottom_frac=.95, tophat=41)
        local = LocalRoad(self.plane.background, self.cal, self.plane)
        self.assertEqual(local.pitch(160, 160, 80), 0.)
        local.fit = (np.array([[110, 160], [160, 160], [210, 160]]), np.ones(3)*60, np.ones(3)*.01, np.ones(3)*.04)
        self.assertTrue(-.2 <= local.pitch(160, 160, 80) < 0.)
        self.assertEqual(local.pitch(10, 10, 20), 0.)
