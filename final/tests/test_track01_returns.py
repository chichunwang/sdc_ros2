"""Causal checks for returns after missed detections."""
import unittest
from types import SimpleNamespace

import numpy as np

from mot.pipeline import variant
from mot.tracker import OnlineTracker
from mot.vision import reid_cost, supplement


class ReturnTest(unittest.TestCase):
    def setUp(self):
        self.tr = OnlineTracker(variant('t1_11a').tracker)
        self.tr.cam_w = np.array([100., -35., 1.])
        self.obj = SimpleNamespace(x=np.array([130., -35., 0., 0., 0.]), tsu=1, hits=7)

    def test_ratio_is_symmetric_and_camera_relative(self):
        self.assertFalse(self.tr._range_ok(self.obj, [146., -35., 0.]))
        self.assertTrue(self.tr._range_ok(self.obj, [145., -35., 0.]))
        self.assertFalse(self.tr._range_ok(self.obj, [119., -35., 0.]))
        self.assertTrue(self.tr._range_ok(self.obj, [120., -35., 0.]))
        self.obj.x[0] = 106.
        self.assertTrue(self.tr._range_ok(self.obj, [114., -35., 0.]))

    def test_only_confirmed_returns_are_gated(self):
        self.obj.tsu = 0
        self.assertTrue(self.tr._range_ok(self.obj, [180., -35., 0.]))
        self.obj.tsu = 3
        self.obj.hits = 1
        self.assertTrue(self.tr._range_ok(self.obj, [180., -35., 0.]))

    def test_gate_precedes_assignment_in_both_stages(self):
        self.obj.P = np.eye(5) * 500.
        self.obj.cls = 'Car'
        self.obj.active = True
        self.tr.tracks = [self.obj]
        for mode in ('maha', 'iou'):
            got = self.tr._associate([0], [0, 1], np.array([[160., -35., 0.], [134., -35., 0.]]),
                                     [np.eye(3)]*2, ['Car']*2, [(1., 1., 8., 8.), (2., 1., 9., 8.)],
                                     {0: (1., 1., 8., 8.)}, mode)
            self.assertEqual(got, [(0, 1)])

    def test_car_veto_changes_no_other_costs(self):
        tracks = [SimpleNamespace(cls=k, tsu=n, appearance=np.array([1., 0.]))
                  for k, n in [('Car', 2), ('Scooter', 4), ('Car', 0)]]
        cost = np.ones((3, 2))
        reid_cost(cost, tracks, np.eye(2), 'iou', .7, car_veto=True)
        np.testing.assert_array_equal(cost, [[1., np.inf], [1., 1.], [1., 1.]])

    def test_scooter_only_rescue(self):
        src = np.array([[0., 0., 3., 3., .99, 2.], [5., 5., 7., 7., .99, 3.]])
        got = supplement(np.empty((0, 6)), src, .2, .5, 3)
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0, 5], 3)
        self.assertLess(got[0, 4], .5)

    def test_config(self):
        for name in ('reacq_range_ratio=.5','reid_car_veto=1','gate_before_assignment=1+reacq_range_ratio=-1'):
            with self.assertRaises(ValueError):
                variant(name)
