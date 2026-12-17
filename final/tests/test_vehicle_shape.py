"""Causality, geometry and failure cases for per-track vehicle sizing."""
from types import SimpleNamespace as NS
import unittest

import numpy as np

from mot.body_fit import body_points
from mot.pipeline import variant
from mot.vehicle_shape import VehicleShape, refine_vehicle
from mot.road_grid import RoadGrid


def make_grid():
    T = np.array([[0.,-1.,0.,0.], [0.,0.,-1.,0.], [1.,0.,0.,0.], [0.,0.,0.,1.]])
    calib = NS(K=np.array([[950.,0.,640.],[0.,950.,360.],[0.,0.,1.]]), D=np.zeros(5),
               T_cam_ego=T, width=1280, height=720)
    return RoadGrid(calib, [0.,-1.,0.], 1.77)


def frame_at(time, dims=(4.65, 1.82, 1.47)):
    grid = make_grid()
    pose = np.r_[20., 0., np.pi/2, dims]
    points = grid.project(body_points(grid, pose)[0])
    box = np.r_[points[:16].min(axis=0), points[:16].max(axis=0)]
    anchors = [(*points[i], .85) for i in (12, 15)]
    body = dict(pose=pose, yaw=pose[2], lane=pose[2], cues=[.4, .5, .5, .5, .85])
    event = dict(body=body, box=box, method='clear', blocked=[], anchors=anchors)
    return NS(events={0:event}, labels=np.full((90,160), 13, np.uint8), time=time, grid=grid)


class VehicleShapeTest(unittest.TestCase):
    def setUp(self):
        self.z = np.array([21., 0., -1.])
        self.s = VehicleShape()

    def apply(self, frame, mode='range'):
        return refine_vehicle(frame, 0, self.s, self.z, np.eye(4), mode)

    def warm(self):
        for i in range(9):
            self.apply(frame_at(.1*i))

    def test_past_only_and_bounds(self):
        for t in [0., .1, .2]:
            np.testing.assert_array_equal(self.apply(frame_at(t)), self.z)
        frame = frame_at(.3)
        q = self.apply(frame)
        self.assertTrue(frame.events[0]['size']['ready'])
        self.assertLess(q[0], self.z[0])
        self.assertGreaterEqual(q[0], self.z[0]-.55)
        np.testing.assert_array_equal(self.apply(frame), self.z)
        self.assertEqual(len(self.s.samples), 4)
        self.assertEqual(self.apply(frame_at(.4), 'bearing')[0], self.z[0])

    def test_track_isolation_and_size_order(self):
        estimates = []
        for dims in [(3.85,1.69,1.46), (4.99,1.94,1.92)]:
            self.s = VehicleShape()
            self.assertFalse(self.s.estimate()[-1])
            for i in range(12):
                self.apply(frame_at(.1*i, dims))
            estimates.append(self.s.estimate()[0])
        self.assertTrue((estimates[0] < estimates[1]).all())
        np.testing.assert_allclose(estimates[1], [4.99,1.94,1.92], atol=.21)

    def test_foreground_missing_wheels_and_expiry(self):
        self.warm()
        count = len(self.s.samples)
        for i in range(5):
            f = frame_at(1.+i*.1)
            event = f.events[0]
            if i == 0:
                event['blocked'] = [event['box']]
            elif i == 1:
                f.labels[:] = 5
            elif i == 2:
                event['anchors'].pop()
            elif i == 3:
                event['anchors'][0] = (400., 100., .95)
            else:
                event['body']['cues'] = [.2, 0., 0., 1., .95]
            np.testing.assert_array_equal(self.apply(f), self.z)
            self.assertEqual(count, len(self.s.samples))
        np.testing.assert_array_equal(self.apply(frame_at(6.)), self.z)
        self.assertEqual(len(self.s.samples), 1)

    def test_bad_size_or_depth_cannot_pull_the_report(self):
        self.warm()
        n = len(self.s.samples)
        f = frame_at(1.)
        f.events[0]['box'][1] -= 80.
        np.testing.assert_array_equal(self.apply(f), self.z)
        self.z[0] = 30.
        np.testing.assert_array_equal(self.apply(frame_at(1.1)), self.z)
        self.assertEqual(len(self.s.samples), n)

    def test_independent_size_and_range(self):
        def step(i, anchors=True, depth=20., occlusion=False):
            f = frame_at(.1*i)
            f.meas = [NS(score=.9, cues={'net':depth})]
            event = f.events[0]
            event['body']['before'] = self.z
            if not anchors:
                event['anchors'] = []
            if occlusion:
                event['blocked'] = [event['box']]
            return self.apply(f, 'guarded'), event['size']
        step(0, depth=np.nan)
        step(1, occlusion=True)
        self.assertFalse(self.s.samples)
        for i in range(2, 9):
            z, s = step(i, anchors=False)
            np.testing.assert_array_equal(z, self.z)
        self.assertTrue(s['ready'])
        q, s = step(9)
        self.assertEqual(s['reason'], 'range')
        self.assertTrue(0. < self.z[0]-q[0] <= .350001)
        self.z[0] = (s['shape_depth']+s['wheel_depth'])/2
        self.assertEqual(step(10)[1]['reason'], 'conflict')

    def test_configuration(self):
        self.assertEqual(variant('t1_30a').tracker.vehicle_shape, 'bearing')
        self.assertEqual(variant('t1_30b').tracker.vehicle_shape, 'range')
        self.assertFalse(variant('t1_21d').tracker.vehicle_shape)
        self.assertTrue(variant('t1_30c').tracker.heading_hold)
        self.assertEqual(variant('t1_30d').tracker.vehicle_shape, 'guarded')
        with self.assertRaises(ValueError):
            variant('vehicle_shape=range')

