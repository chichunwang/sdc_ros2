import unittest
from types import SimpleNamespace

import numpy as np

from mot.lift import CAR, LiftParams, depth_cues, fuse


class GroundSigOwnTest(unittest.TestCase):
    """ground_sig_own: the ground cue's error grows with its own reading beyond the calibrated range (Track02)."""

    def test_default_is_off(self):
        self.assertFalse(LiftParams().ground_sig_own)

    def test_far_ground_outlier_loses_weight(self):
        # Test M01 parked car: ground cue 146 m (road slope), height 41.6 m, net 38.5 m
        cues = dict(ground=146.3, height=41.6, net=38.5)
        z0, _ = fuse(cues, CAR, LiftParams())
        z1, _ = fuse(cues, CAR, LiftParams(ground_sig_own=True))
        self.assertGreater(z0, 60.0)
        self.assertLess(z1, 47.0)
        self.assertGreater(z1, 38.5)

    def test_class_list(self):
        cues = dict(ground=146.3, height=41.6, net=38.5)
        z0, _ = fuse(cues, CAR, LiftParams())
        z1, _ = fuse(cues, CAR, LiftParams(ground_sig_own=True, ground_sig_own_cls='Scooter'))
        self.assertEqual(z0, z1)

    def test_inside_calibrated_range_unchanged(self):
        cues = dict(ground=24.0, height=25.5, net=26.0)
        z0, s0 = fuse(cues, CAR, LiftParams())
        z1, s1 = fuse(cues, CAR, LiftParams(ground_sig_own=True))
        self.assertEqual(z0, z1)
        self.assertEqual(s0, s1)


class CutCarWhTest(unittest.TestCase):
    """cut_car_wh: a narrow side-cut Car box (hood before roof) drops its height cue (Track01)."""

    @staticmethod
    def _calib():
        # forward-looking camera 1.5 m above the ego origin: cam x = -ego y, cam y = -ego z, cam z = ego x
        R = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = -R @ np.array([0.0, 0.0, 1.5])
        K = np.array([[1000.0, 0.0, 720.0], [0.0, 1000.0, 464.0], [0.0, 0.0, 1.0]])
        return SimpleNamespace(T_cam_ego=T, K=K, D=np.zeros(5), width=1440, height=928)

    def test_default_is_off(self):
        self.assertEqual(LiftParams().cut_car_wh, 0.0)

    def test_narrow_side_cut_car_drops_height(self):
        cal = self._calib()
        sliver = (1430.0, 470.0, 1440.0, 500.0)          # w/h 0.33 at the right border
        c0 = depth_cues(cal, CAR, sliver, 20.0, LiftParams())
        c1 = depth_cues(cal, CAR, sliver, 20.0, LiftParams(cut_car_wh=0.7))
        self.assertTrue(np.isfinite(c0['height']))
        self.assertTrue(np.isnan(c1['height']))
        self.assertEqual(c0['ground'], c1['ground'])
        self.assertEqual(c0['net'], c1['net'])

    def test_wide_or_uncut_car_keeps_height(self):
        cal, p = self._calib(), LiftParams(cut_car_wh=0.7)
        wide_cut = (0.0, 440.0, 80.0, 500.0)              # w/h 1.33 at the left border: roof visible
        uncut = (700.0, 470.0, 710.0, 500.0)              # narrow but not cut
        for box in (wide_cut, uncut):
            self.assertEqual(depth_cues(cal, CAR, box, 20.0, p)['height'],
                             depth_cues(cal, CAR, box, 20.0, LiftParams())['height'])


if __name__ == '__main__':
    unittest.main()
