"""queue_mode=band: stopped cars in the travel lane left of the ego path (right-hand traffic) are output,
kerb-side parked cars to the right are not; range / speed limits; online prefix property; off = unchanged."""
import unittest

import numpy as np

from mot.geometry import inv_T, make_T, transform, yaw_matrix
from mot.tracker import OnlineTracker, TrackerConfig

DT = 0.1


def run(cfg, world_points, n, pose=None):
    tr = OnlineTracker(cfg)
    outs = []
    for k in range(n):
        t = k * DT
        T = pose(t) if pose else make_T(yaw_matrix(0.0), [8.0 * t, 0.0, 0.0])
        dets = [(c, transform(inv_T(T), p)[0], 0.9) for c, p in world_points(t)]
        outs.append(tr.step(int(t * 1e9), T, dets))
    return outs


def band(**kw):
    return TrackerConfig(queue_mode='band', queue_max_v=3.0, queue_max_range=35.0, **kw)


class QueueBandTest(unittest.TestCase):
    def test_left_lane_queue_is_output_right_kerb_is_not(self):
        cars = lambda t: [('Car', np.array([30.0, 3.3, -1.0])), ('Car', np.array([30.0, -4.5, -1.0]))]
        outs = run(band(), cars, 30)
        ys = [o[3] for frame in outs for o in frame]
        self.assertGreater(len(ys), 10)
        self.assertTrue(all(y > 0 for y in ys))           # only the left (oncoming-lane) car
        self.assertEqual(len({o[0] for frame in outs for o in frame}), 1)

    def test_off_outputs_neither(self):
        cars = lambda t: [('Car', np.array([30.0, 3.3, -1.0])), ('Car', np.array([30.0, -4.5, -1.0]))]
        self.assertEqual(sum(len(o) for o in run(TrackerConfig(), cars, 30)), 0)

    def test_far_left_parking_row_and_range(self):
        far_row = lambda t: [('Car', np.array([30.0, 9.0, -1.0]))]
        self.assertEqual(sum(len(o) for o in run(band(), far_row, 30)), 0)
        far = lambda t: [('Car', np.array([70.0, 3.3, -1.0]))]
        outs = run(band(), far, 30)          # ego at 8 m/s: range 70 -> 46.8 m, always beyond 35 m
        self.assertEqual(sum(len(o) for o in outs), 0)

    def test_curved_road_uses_the_predicted_path(self):
        # ego on a left curve (R = 100 m); a car parked on the right kerb of the curve, 30 m ahead along the arc.
        R = 100.0

        def pose(t):
            a = 8.0 * t / R
            return make_T(yaw_matrix(a), [R * np.sin(a), R * (1 - np.cos(a)), 0.0])

        def at(s, off):     # point at arc length s, lateral offset off (left positive)
            a = s / R
            return np.array([(R - off) * np.sin(a), R - (R - off) * np.cos(a), -1.0])
        kerb = lambda t: [('Car', at(40.0, -4.5))]
        outs = run(band(), kerb, 30, pose)
        # in the ego frame the kerb car drifts left of the straight heading line, but not of the curved path
        self.assertEqual(sum(len(o) for o in outs), 0)
        lane = lambda t: [('Car', at(40.0, 3.3))]
        self.assertGreater(sum(len(o) for o in run(band(), lane, 30, pose)), 10)

    def test_online_prefix_property(self):
        cars = lambda t: [('Car', np.array([30.0, 3.3, -1.0])), ('Car', np.array([25.0 + 6 * t, 0.2, -1.0]))]
        full = run(band(), cars, 40)
        part = run(band(), cars, 25)
        self.assertEqual(full[:25], part)


if __name__ == '__main__':
    unittest.main()
