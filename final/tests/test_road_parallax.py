"""mot/road_parallax.py and the tracker's write-time out_shift.

Synthetic two-view road: a tilted global plane plus a raised patch around the target, a history camera whose pose
baseline is 5 % too long and whose rotation is 0.1 deg off. The fit must recover the patch's depth correction, and
the write-time offset must change only the written position of the track that was matched in that frame."""
import unittest

import numpy as np

from mot.dataset import Calib
from mot.geometry import inv_T, make_T
from mot.metric_surface import CLEARANCE
from mot.road_parallax import RoadParallax, _PoseBuffer
from mot.tracker import OnlineTracker, TrackerConfig


def calib():
    R = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])   # camera z = ego x, camera x = -ego y
    t = -R @ np.array([1.5, 0., 0.])                              # camera at ego (1.5, 0, 0)
    return Calib(np.array([[1040., 0., 640.], [0., 1040., 360.], [0., 0., 1.]]), np.zeros(5), make_T(R, t), 1280, 720)


def rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0., np.sin(a)], [0., 1., 0.], [-np.sin(a), 0., np.cos(a)]])


SLOPE = 0.004          # road rises 4 mm per metre ahead
PATCH = (15., 38., -6., 6., .10)   # raised 0.10 m around the target


def surface(x, y):
    z = -CLEARANCE + SLOPE * (x - 1.5)
    inside = (x >= PATCH[0]) & (x <= PATCH[1]) & (y >= PATCH[2]) & (y <= PATCH[3])
    return z + np.where(inside, PATCH[4], 0.)


def project(c, X_ego):
    pc = X_ego @ c.T_cam_ego[:3, :3].T + c.T_cam_ego[:3, 3]
    return np.column_stack((pc[:, 0] / pc[:, 2] * c.K[0, 0] + c.K[0, 2], pc[:, 1] / pc[:, 2] * c.K[1, 1] + c.K[1, 2]))


class PoseBufferTest(unittest.TestCase):
    def test_interpolation_and_bounded_extrapolation(self):
        b = _PoseBuffer(max_extrap=.2)
        for k in range(3):
            b.push(.1 * k, make_T(np.eye(3), [1. * k, 0., 0.]))
        self.assertAlmostEqual(b.at(.15)[0, 3], 1.5, places=6)
        self.assertAlmostEqual(b.at(.25)[0, 3], 2.5, places=6)    # last twist, 50 ms past the latest pose
        self.assertIsNone(b.at(.5))                               # too far past the latest pose
        self.assertIsNone(b.at(-.1))                              # before the first seen pose
        b.push(.3, make_T(np.eye(3), [9., 0., 0.]))               # a later pose changes nothing already returned
        with self.assertRaises(ValueError):
            b.push(.2, np.eye(4))


class RoadFitTest(unittest.TestCase):
    def setUp(self):
        c = self.c = calib()
        rng = np.random.default_rng(0)
        x = np.r_[rng.uniform(5, 50, 260), rng.uniform(20, 30, 60)]
        y = np.r_[rng.uniform(-6, 6, 260), rng.uniform(-2.5, 2.5, 60)]
        X = np.column_stack((x, y, surface(x, y)))
        # true history ego pose in the current ego frame: 8 m back, pitched 0.1 deg
        Rh, th = rot_y(.1), np.array([-8., 0., 0.])
        Xh = (X - th) @ Rh
        p, q = project(c, X), project(c, Xh)
        ok = (p[:, 0] > 0) & (p[:, 0] < c.width) & (p[:, 1] < c.height) & (q[:, 0] > 0) & (q[:, 0] < c.width)
        self.p, self.q = p[ok], q[ok]
        # pose-derived relative pose: baseline 8 / 0.95 m and no pitch
        Tci = inv_T(c.T_cam_ego)
        self.rel = inv_T(make_T(np.eye(3), [-8. / .95, 0., 0.]) @ Tci) @ Tci
        target = np.array([[25., 0., surface(np.array([25.]), np.array([0.]))[0]]])
        u, v = project(c, target)[0]
        self.box = (u - 40., v - 60., u + 40., v)
        pc = target[0] @ c.T_cam_ego[:3, :3].T + c.T_cam_ego[:3, 3]
        ray = pc / pc[2]
        n0 = c.T_cam_ego[:3, :3][:, 2]
        self.dz_true = pc[2] - (-CLEARANCE / float(ray @ n0))

    def solve(self):
        rp = RoadParallax(min_global=40, max_global_px=1.)
        rp.frame_diag = dict(reason='ok')
        n0 = self.c.T_cam_ego[:3, :3][:, 2]
        rp._solve(self.c, self.p, self.q, self.rel, n0 / CLEARANCE, np.zeros(3))
        return rp

    def test_scale_rotation_and_patch_correction(self):
        rp = self.solve()
        self.assertIsNotNone(rp.state, rp.frame_diag)
        self.assertAlmostEqual(rp.frame_diag['scale'], .95, delta=.02)
        self.assertLess(self.dz_true, -1.)                        # raised, rising road: the contact is nearer
        dz, diag = rp.delta(self.box, [self.box])
        self.assertEqual(diag['reason'], 'applied', diag)
        self.assertAlmostEqual(dz, self.dz_true, delta=.15 * abs(self.dz_true))
        self.assertLess(diag['err_new'], diag['err_old'])

    def test_gates_give_zero(self):
        rp = self.solve()
        x1, y1, x2, y2 = self.box
        occluder = (x1 - 10, y1 + 20, x2 + 10, y2 + 30)          # a nearer box hides the contact
        self.assertEqual(rp.delta(self.box, [self.box, occluder]), (0., rp.delta(self.box, [self.box, occluder])[1]))
        self.assertEqual(rp.delta(self.box, [self.box, occluder])[1]['reason'], 'occluded')
        cut = (x1, y1, x2, self.c.height - 1)
        self.assertEqual(rp.delta(cut, [cut])[0], 0.)
        far = RoadParallax()
        far.frame_diag = dict(reason='baseline')
        self.assertEqual(far.delta(self.box, [self.box])[0], 0.)  # no fitted state: no correction


class OutShiftTest(unittest.TestCase):
    def run_tracker(self, shift_at=None, duplicate_at=None):
        tr = OnlineTracker(TrackerConfig(activity_gate=False))
        outs = []
        for k in range(8):
            dets = [('Car', np.array([20. + k, 0., -1.]), .9)]
            shift = [np.array([0., 0., 0.5])] if k == shift_at else None
            outs.append(tr.step(int(k * 1e8), np.eye(4), [] if k == duplicate_at else dets,
                                duplicate=k == duplicate_at, out_shift=shift))
        return outs

    def test_only_written_position_of_that_frame_changes(self):
        base, shifted = self.run_tracker(), self.run_tracker(shift_at=5)
        self.assertTrue(base[5])
        for k, (a, b) in enumerate(zip(base, shifted)):
            self.assertEqual([o[:2] for o in a], [o[:2] for o in b])           # ids and classes unchanged
            if k == 5:
                self.assertAlmostEqual(b[0][4] - a[0][4], .5)
                self.assertEqual(a[0][2:4], b[0][2:4])
            else:
                self.assertEqual(a, b)                                          # the state was never changed

    def test_no_shift_on_a_repeated_image(self):
        base = self.run_tracker(duplicate_at=6)
        shifted = self.run_tracker(shift_at=5, duplicate_at=6)
        self.assertEqual(base[6], shifted[6])


if __name__ == '__main__':
    unittest.main()


class OutAltTest(unittest.TestCase):
    """The independent output filter (out_alt) equals a KF fed with the alternative measurement."""

    def run_tracker(self, offset=None, shifted=False):
        tr = OnlineTracker(TrackerConfig(activity_gate=False))
        rng = np.random.default_rng(1)
        outs = []
        for k in range(12):
            z = np.array([30. - 1.5 * k, 2., -1.]) + rng.normal(0, .3, 3)
            d = np.array([.8, -.2, 0.])
            Rm = np.diag([.5, .1, .1]) ** 2           # same measurement covariance in both runs (same gains)
            dets = [('Car', z + d if shifted else z, .9, Rm)]
            outs.append(tr.step(int(k * 1e8), np.eye(4), dets, out_alt=None if offset is None else [d * offset]))
        return outs

    def test_zero_offset_is_identical(self):
        self.assertEqual(self.run_tracker(), self.run_tracker(offset=0.))

    def test_equals_a_filter_on_the_alternative_measurement(self):
        written, direct, base = self.run_tracker(offset=1.), self.run_tracker(shifted=True), self.run_tracker()
        for a, b, c in zip(written, direct, base):
            self.assertEqual([o[:2] for o in a], [o[:2] for o in c])       # ids and classes from the tracking state
            for oa, ob in zip(a, b):
                np.testing.assert_allclose(oa[2:], ob[2:], atol=1e-9)
