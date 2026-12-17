"""Known-position, causal grid/occlusion checks."""
import unittest
from types import SimpleNamespace as NS

import cv2
import numpy as np

from mot.pipeline import variant
from mot.road_grid import GridFrame, RoadGrid, Reference, visible_edge, wheel_pair, wheels


class GridTest(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[1000.,0.,720.],[0.,1000.,464.],[0.,0.,1.]])
        self.T = np.array([[0.,-1.,0.,.1],[0.,0.,-1.,.02],[1.,0.,0.,-.1],[0.,0.,0.,1.]])
        self.calib = NS(K=self.K, D=np.array([-.07,.09,-.0004,-.0002,0.]),
                        T_cam_ego=self.T, width=1440, height=928)
        self.normal = [.02,-1.,-.03]
        self.grid = RoadGrid(self.calib, self.normal, 1.77)

    def test_round_trip_with_slope_and_distortion(self):
        q = self.grid.surface([[10.,-4.],[15.,5.],[38.,-17.],[45.,2.]])
        np.testing.assert_allclose(self.grid.ground(self.grid.project(q)), q, atol=1e-5)
        self.assertTrue(np.isnan(self.grid.ground([[720,200]])).all())

    def test_tilted_grid_spacing(self):
        _, x, uv = next(self.grid.lines((10,14),(-4,4)))
        np.testing.assert_allclose(self.grid.ground(uv)[:,0], x, atol=1e-5)

    def test_baseline_and_unknown_mode(self):
        self.assertFalse(variant('t1_19i').tracker.car_occlusion)
        self.assertEqual(variant('t1_20c').tracker.car_occlusion, 'wheel')
        with self.assertRaises(ValueError):
            variant('car_occlusion=wheel')

    def test_visible_end_and_ambiguity(self):
        left, right = [500,400,665,580], [775,410,900,580]
        self.assertEqual(visible_edge((665,450,820,530), (720,200), [left]), 720)
        self.assertEqual(visible_edge((620,450,775,530), (720,200), [right]), 720)
        self.assertIsNone(visible_edge((665,450,775,530), (720,200), [left,right]))

    def test_synthetic_wheels_and_occluder(self):
        im = np.full((928,1440), 150, np.uint8)
        for u in [655,785]:
            cv2.circle(im,(u,535),16,20,-1)
            cv2.circle(im,(u,535),9,180,-1)
        box = (610,470,830,551)
        road = np.zeros_like(im)
        pair = wheel_pair(wheels(im,box,[],road), box, self.grid)
        self.assertEqual(len(pair),2)
        np.testing.assert_allclose([a[:2] for a in pair], [[655,551],[785,551]],atol=2)
        self.assertFalse(wheel_pair(wheels(im,box,[(620,400,690,590)],road),box,self.grid))
        self.assertFalse(wheels(im,box,[],np.ones_like(im)))

    def scene(self, mode, depth=15.):
        frame = NS(calib=self.calib, camera_timestamp_ns=10**9, image_path=None)
        meas = [NS(box=(665.,420.,820.,505.),score=.9,zc=20.),
                NS(box=(500.,410.,665.,580.),score=.9,zc=depth)]
        scene = GridFrame(frame,self.normal,1.77,None,meas,mode)
        prior = np.array([20.1,.1,.02])
        self.args = [0,[Reference(t,4000.,1700.,None) for t in (.7,.8,.9)],
                     prior+[0.,-.45,0.],np.eye(3), prior,np.eye(4)]
        return scene

    def test_occluded_end_correction(self):
        scene = self.scene('edge')
        z,cov = scene.correct(*self.args)
        self.assertEqual(scene.events[0]['method'],'edge')
        self.assertLess(np.linalg.norm(z-self.args[4]),.01)
        self.assertGreater(cov[1,1],1.)

    def test_background_cannot_mask_foreground(self):
        scene = self.scene('edge',depth=25.)
        z,cov = scene.correct(*self.args)
        np.testing.assert_array_equal(z,self.args[2])
        np.testing.assert_array_equal(cov,self.args[3])

    def test_hidden_wheel_uses_visible_counterpart(self):
        scene = self.scene('wheel')
        pts = [(785,525,.8)]
        scene.candidates = lambda *a: pts
        offsets = self.args[4][:2] - scene.grid.ground([[655,525],[785,525]])[:,:2]
        for ref in self.args[1]:
            ref.offsets = offsets
        z,_ = scene.correct(*self.args)
        np.testing.assert_allclose(z,self.args[4])
        self.assertEqual(scene.events[0]['method'],'wheel')

    def test_stale_reference_is_not_used(self):
        scene = self.scene('edge')
        scene.time = 3.
        z,_ = scene.correct(*self.args)
        np.testing.assert_array_equal(z,self.args[2])
        self.assertEqual(self.args[1],[])


    def test_bearing_preserves_optical_depth_and_bounds_motion(self):
        scene = self.scene('guard')
        scene.candidates = lambda *a: [(785,525,.8)]
        offsets = self.args[4][:2] - scene.grid.ground([[655,525],[785,525]])[:,:2]
        for ref in self.args[1]:
            ref.offsets = offsets
        z,_ = scene.correct(*self.args)
        self.assertEqual(scene.events[0]['method'],'wheel')
        self.assertAlmostEqual(self.T[2,:3]@z,self.T[2,:3]@self.args[2])
        self.assertLess(np.linalg.norm(z-self.args[4]),.01)

    def test_blocked_bottom_increases_range_uncertainty(self):
        scene = self.scene('guard')
        scene.candidates = lambda *a: []
        scene.meas[0].box = (665.,420.,820.,480.)
        _,cov = scene.correct(*self.args)
        self.assertGreater(cov[0,0],1.)

    def test_flat_shadow_cannot_supply_rim(self):
        im = np.full((928,1440), 150, np.uint8)
        im[510:552,610:831] = 30
        self.assertFalse(wheels(im,(610,470,830,551),[],np.zeros_like(im),rim=True))


    def test_predicted_border_preempts_one_sided_correction(self):
        scene = self.scene('grid_no_wheel')
        scene.meas[0].box = (1300.,420.,1436.,505.)
        self.args[4][1] = -13.5
        z,cov = scene.correct(*self.args)
        self.assertEqual(scene.events[0]['method'],'border')
        np.testing.assert_array_equal(z,self.args[2])
        np.testing.assert_array_equal(cov,self.args[3])

    def test_uncertain_scale_does_not_create_a_missing_side(self):
        scene = self.scene('grid_no_wheel')
        self.args[3] = np.eye(3)*16
        z,cov = scene.correct(*self.args)
        np.testing.assert_array_equal(z,self.args[2])
        np.testing.assert_array_equal(cov,self.args[3])
