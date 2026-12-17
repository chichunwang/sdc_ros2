"""Synthetic car, visibility, projection and reporting invariants."""
import unittest
from types import SimpleNamespace as NS

import cv2
import numpy as np

from mot.body_fit import Appearance, DEFAULT, body_points, correct_body, lane_axis, match, project
from mot.pipeline import variant
from mot.road_grid import RoadGrid


def scene(pose, cut=False):
    K = np.array([[950.,0.,640.], [0.,950.,360.], [0.,0.,1.]])
    T = np.array([[0.,-1.,0.,0.], [0.,0.,-1.,0.], [1.,0.,0.,0.], [0.,0.,0.,1.]])
    grid = RoadGrid(NS(K=K, D=np.array([-.07,.09,-.0004,-.0002,0.]),
                       T_cam_ego=T, width=1280, height=720), [0.,-1.,0.], 1.77)
    uv = grid.project(body_points(grid, pose)[0])
    points = np.rint(uv).astype(np.int32)
    im = np.full((720,1280,3), 80, np.uint8)
    cv2.fillConvexPoly(im, cv2.convexHull(points[:12]), (188,188,188))
    for a, b in [(8,11), (9,10)]:
        cv2.line(im, points[a], points[b], (240,240,240), 2)
    left = np.sin(pose[2])*pose[0] > np.cos(pose[2])*pose[1]
    ids = [12,15] if left else [13,14]
    glass = [8,11,23,20] if left else [9,10,22,21]
    cv2.fillConvexPoly(im, points[glass], (38,38,38))
    for i in ids:
        radius = round(305/pose[0])
        cv2.circle(im, points[i]-[0,radius], radius, (18,18,18), -1)
    for i in ([16,19] if left else [17,18]):
        cv2.circle(im, points[i], 4, (255,255,255) if i < 18 else (10,20,240), -1)
    l, t = uv[:16].min(axis=0)
    r, b = uv[:16].max(axis=0)
    blocks = []
    if cut:
        r -= .3*(r-l)
        blocks = [(r,t-2,r+230,b+60)]
        cv2.rectangle(im, (int(r),int(t-2)), (int(r+230),int(b+60)), (100,100,125), -1)
    anchors = [(*uv[i],1.) for i in ids if uv[i,0] < r]
    event = dict(box=(l,t,r,b), blocked=blocks, anchors=anchors,
                 cover=.3 if cut else 0., method='edge' if cut else 'clear')
    return grid, im, event


class BodyTest(unittest.TestCase):
    def setUp(self):
        self.pose = np.r_[20.,1.,np.pi/2,DEFAULT]
        self.grid, self.im, self.event = scene(self.pose)

    def test_camera_and_ground(self):
        grid = self.grid
        grid.up = np.array([.02,-.03,1.])
        grid.up /= np.linalg.norm(grid.up)
        pts = body_points(grid, self.pose)[0]
        np.testing.assert_allclose(grid.project(pts), project(grid, self.pose)[0], atol=1e-8)
        np.testing.assert_allclose(grid.surface(pts[12:16,:2]), pts[12:16])
        self.assertAlmostEqual(np.linalg.norm(pts[0]-pts[1]), self.pose[4])
        self.assertAlmostEqual(np.linalg.norm(pts[0]-pts[3]), self.pose[3])

    def test_marking_axes_are_optional(self):
        info = dict(status='used', refine=dict(b=[640.,360.,1.]))
        self.assertAlmostEqual(lane_axis(self.grid, info, [0.,-1.]), -np.pi/2)
        self.assertAlmostEqual(lane_axis(self.grid, info, [1.,0.]), 0.)
        self.assertIsNone(lane_axis(self.grid, info, np.array([.6,.8])))
        self.assertIsNone(lane_axis(self.grid, dict(info,status='rejected'), [1.,0.]))

    def test_hidden_features(self):
        crop = Appearance(self.im, self.event['box'], [(0,0,1280,720)])
        np.testing.assert_allclose(crop.cues(project(self.grid,self.pose), np.array([True])), 0.)

    def test_corrects_offset_and_freezes_occluded_size(self):
        for cut in (True, False):
            grid, im, event = scene(self.pose, cut)
            seed = np.array([20.85,1.34,-.98])
            fit, cues, gain = match(grid, im, event, seed, np.pi/2, DEFAULT, np.pi/2, cut)
            self.assertLess(np.linalg.norm(fit[:2]-self.pose[:2]), .5)
            self.assertGreater(gain, 0.)
            self.assertGreater(cues[-1], .5)
            if cut:
                np.testing.assert_allclose(fit[3:], DEFAULT)

    def test_reporting_modes_and_expiry(self):
        frame = NS(time=2., grid=self.grid, events={0:self.event}, color=self.im, plane_info=None,
                   meas=[NS(box=self.event['box'], score=.9)])
        z = np.array([20.85,1.34,-.98])
        hist = [(0.,DEFAULT)]
        def update(mode, speed=6.):
            return correct_body(frame, 0, hist, z, [0.,speed], np.eye(2), np.eye(4), mode)
        np.testing.assert_equal(update('partial'), z)
        self.assertTrue(all(entry[0] > 1. for entry in hist))
        q = update('bearing')
        self.assertEqual(q[0], z[0])
        self.assertLess(q[1], z[1])
        self.assertLessEqual(np.linalg.norm(update('pose')-z), .240001)
        np.testing.assert_equal(update('pose', 0.), z)
        frame.events[0]['method'] = 'border'
        np.testing.assert_equal(update('pose'), z)

    def test_causal_turn_and_stale_heading(self):
        from mot.body_fit import heading_prior, wrap
        last = (1., DEFAULT, np.deg2rad(176.), np.deg2rad(175.))
        yaw = np.deg2rad(-179.)
        mean, sigma = heading_prior(last, 1.1, yaw)
        self.assertLess(abs(wrap(mean-yaw)), np.deg2rad(1.))
        self.assertIsNone(heading_prior(last, 1.5, yaw))
        self.assertIsNone(heading_prior(last, 1.1, 0.))
        self.assertIsNone(heading_prior(last, 1., yaw))

    def test_config(self):
        self.assertEqual(variant('t1_21a').tracker.body_fit, 'partial')
        self.assertFalse(variant('t1_20f').tracker.body_fit)
        with self.assertRaises(ValueError):
            variant('body_fit=pose')

