"""mot/kerb.py: kerb lines from a synthetic sidewalk label map, and the rider_kerb_line release gate."""
import unittest

import numpy as np

from mot.dataset import Calib
from mot.geometry import inv_T, make_T, transform, yaw_matrix
from mot.kerb import KerbLines
from mot.road_grid import RoadGrid
from mot.tracker import OnlineTracker, TrackerConfig

H_GROUND = 1.78


def calib():
    # camera 1.6 m above the ego origin's ground offset, looking along ego +x (camera z), x right = -y_ego
    R = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])
    t = -R @ np.array([1.5, 0., 0.])
    return Calib(np.array([[700., 0., 640.], [0., 700., 360.], [0., 0., 1.]]), np.zeros(5), make_T(R, t), 1280, 720)


def label_map(c, left, right, scale=0.5):
    """Sidewalk (1) beyond y = left (left side) and y = right (right side), road (0) between, sky (10) above."""
    g = RoadGrid(c, c.T_cam_ego[:3, :3][:, 2], H_GROUND)
    H, W = int(c.height * scale), int(c.width * scale)
    vv, uu = np.mgrid[0:H, 0:W]
    pix = np.column_stack(((uu.ravel() + .5) / scale, (vv.ravel() + .5) / scale))
    p = g.ground(pix)
    lab = np.full(len(pix), 10, np.uint8)
    ok = np.isfinite(p[:, 0]) & (p[:, 0] > 0)
    y = p[:, 1]
    lab[ok] = 0
    lab[ok & ((y > left) | (y < right))] = 1
    return lab.reshape(H, W)


class KerbTest(unittest.TestCase):
    def test_kerb_lines_recover_both_kerbs(self):
        c = calib()
        k = KerbLines(c, label_map(c, 7.0, -4.0), H_GROUND)
        self.assertIsNotNone(k.left)
        self.assertIsNotNone(k.right)
        self.assertAlmostEqual(k.left[0] + k.left[1] * 20, 7.0, delta=0.4)
        self.assertAlmostEqual(k.right[0] + k.right[1] * 20, -4.0, delta=0.4)
        self.assertAlmostEqual(k.inside(20., 5.0), 2.0, delta=0.4)      # 2 m inside the left kerb
        self.assertLess(k.inside(20., 8.5), 0.)                          # on the left sidewalk
        self.assertLess(k.inside(20., -5.0), 0.)                         # on the right sidewalk

    def test_no_sidewalk_no_line(self):
        c = calib()
        k = KerbLines(c, label_map(c, 99., -99.), H_GROUND)
        self.assertIsNone(k.left)
        self.assertIsNone(k.inside(20., 3.))

    def test_rider_on_sidewalk_is_not_released_by_rider_lane(self):
        def run(kerb):
            cfg = TrackerConfig(rider_mode='require', rider_min_ratio=0.5, rider_release=0.8,
                                rider_kerb_line=True, rider_kerb_margin=0.0)
            tr = OnlineTracker(cfg)
            n_out = 0
            for k in range(30):
                t = 0.1 * k
                T = make_T(yaw_matrix(0.), [8. * t, 0., 0.])
                p = transform(inv_T(T), np.array([40., 9., -1.]))[0]
                box = (300., 400., 320., 450.)
                det = ('Scooter', p, 0.9, None, box, True, 1.0, None)
                n_out += len(tr.step(int(t * 1e9), T, [det], kerb_in=[kerb]))
            return n_out
        self.assertEqual(run(-1.0), 0)          # on the sidewalk: waits for motion evidence
        self.assertGreater(run(+2.0), 10)       # in the road: released as before
        self.assertGreater(run(None), 10)       # no kerb line: no evidence, unchanged


if __name__ == '__main__':
    unittest.main()
