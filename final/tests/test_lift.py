import unittest
from types import SimpleNamespace

import numpy as np

from mot.lift import CAR, SCOOTER, LiftParams, depth_cues, fuse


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


class HuberFuseTest(unittest.TestCase):
    """huber_c: smooth down-weighting of a cue that disagrees with the other two (Track01)."""

    def test_default_is_off(self):
        self.assertEqual(LiftParams().huber_c, 0.0)

    def test_two_cues_unchanged(self):
        cues = dict(ground=30.0, net=20.0)
        self.assertEqual(fuse(cues, SCOOTER, LiftParams()), fuse(cues, SCOOTER, LiftParams(huber_c=3.0)))

    def test_consistent_cues_nearly_unchanged(self):
        cues = dict(ground=24.0, height=25.0, net=24.5)
        z0, _ = fuse(cues, SCOOTER, LiftParams())
        z1, _ = fuse(cues, SCOOTER, LiftParams(huber_c=3.0))
        self.assertAlmostEqual(z0, z1, delta=0.01)

    def test_failed_net_cue_is_down_weighted(self):
        # Test S02 scooter: net cue 12.3 m against ground 37.4 m / height 28.9 m
        cues = dict(ground=37.4, height=28.9, net=12.3)
        z0, s0 = fuse(cues, SCOOTER, LiftParams())
        z1, s1 = fuse(cues, SCOOTER, LiftParams(huber_c=3.0))
        self.assertGreater(z1, z0 + 1.0)    # default (DAv2) tables: 27.4 -> 29.1 m; MoGe-2 run: 23.9 -> 30.5 m
        self.assertGreater(s1, s0)          # disagreement -> larger fused std

    def test_continuous_unlike_consensus(self):
        nets = np.arange(12.0, 24.0, 0.05)
        def steps(p):
            z = [fuse(dict(ground=37.4, height=28.9, net=n), SCOOTER, p)[0] for n in nets]
            return np.abs(np.diff(z)).max()
        self.assertLess(steps(LiftParams(huber_c=3.0)), 0.3)
        self.assertGreater(steps(LiftParams(consensus_k=3.0)), 1.0)


class BusTruckIouTest(unittest.TestCase):
    """bus_truck_iou: a car box on a vehicle YOLO prefers to call bus / truck is dropped (Track01)."""

    def test_default_is_off(self):
        self.assertEqual(LiftParams().bus_truck_iou, 0.0)

    def test_minibus_car_box_dropped_only_when_bus_preferred(self):
        from mot.lift import merge_classes
        raw = np.array([[1280, 379, 1438, 479, 0.74, 5], [1281, 379, 1440, 479, 0.63, 2], [100, 400, 200, 460, 0.9, 2]])
        kept0 = [o for o in merge_classes(raw, LiftParams()) if o[0] == CAR]
        kept1 = [o for o in merge_classes(raw, LiftParams(bus_truck_iou=0.7)) if o[0] == CAR]
        self.assertEqual(len(kept0), 2)
        self.assertEqual(len(kept1), 1)
        cab = np.array([[0, 441, 58, 530, 0.47, 7], [1, 440, 58, 530, 0.59, 2]])   # YOLO prefers car: kept
        self.assertEqual(len([o for o in merge_classes(cab, LiftParams(bus_truck_iou=0.7)) if o[0] == CAR]), 1)



class OccReportTest(unittest.TestCase):
    """occ_report: a second, occlusion-masked centre for the reporting filter; the association centre is unchanged."""

    def _run(self, p):
        from mot.lift import lift_frame
        cal = CutCarWhTest._calib()
        depth = np.full((928, 1440), 60.0, np.float32)
        depth[450:520, 650:760] = 20.0                   # the nearer car in front
        raw = np.array([[700, 440, 800, 480, 0.9, 2],     # far car, lower-left part hidden
                        [650, 450, 760, 520, 0.8, 2]], float)
        return lift_frame(raw, cal, depth, p)

    def test_default_off(self):
        self.assertFalse(LiftParams().occ_report)
        self.assertTrue(all(m.xyz_report is None for m in self._run(LiftParams())))

    def test_only_reporting_centre_changes(self):
        base, rep = self._run(LiftParams()), self._run(LiftParams(occ_report=True))
        for a, b in zip(base, rep):
            np.testing.assert_array_equal(a.xyz, b.xyz)
            self.assertEqual(a.zc, b.zc)
        far = [m for m in rep if m.box[1] == 440.0][0]
        near = [m for m in rep if m.box[1] == 450.0][0]
        self.assertIsNone(near.xyz_report)                # nothing in front of the near car
        self.assertGreater(np.linalg.norm(far.xyz_report), np.linalg.norm(far.xyz) + 1.0)


if __name__ == '__main__':
    unittest.main()
