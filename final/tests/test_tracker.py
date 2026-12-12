import unittest

import numpy as np

from mot.geometry import inv_T, make_T, transform, yaw_matrix
from mot.hota import evaluate
from mot.synthetic import simulate
from mot.tracker import OnlineTracker, TrackerConfig

DT = 0.1


def ego(t, speed=8.0):
    return make_T(yaw_matrix(0.0), [speed * t, 0.0, 0.0])


def run(tracker, world_points, n, ego_speed=8.0, drop=()):
    """world_points(t) -> list of (cls, xyz_world). Returns per-frame outputs."""
    outs = []
    for k in range(n):
        t = k * DT
        T = ego(t, ego_speed)
        dets = [] if k in drop else [(c, transform(inv_T(T), p)[0], 0.9) for c, p in world_points(t)]
        outs.append(tracker.step(int(t * 1e9), T, dets))
    return outs


class TrackerTest(unittest.TestCase):
    def test_parked_car_seen_from_moving_ego_is_not_output(self):
        outs = run(OnlineTracker(), lambda t: [('Car', np.array([60.0, -5.0, -1.0]))], 40)
        self.assertEqual(sum(len(o) for o in outs), 0)

    def test_moving_car_keeps_one_id_through_short_dropout(self):
        outs = run(OnlineTracker(), lambda t: [('Car', np.array([20.0 + 12.0 * t, 3.5, -1.0]))], 60,
                   drop=range(30, 34))
        ids = {o[0] for frame in outs for o in frame}
        self.assertEqual(ids, {'1'})
        self.assertTrue(all(len(outs[k]) == 1 for k in range(10, 30)))
        # output is in the current ego frame: relative x = 20 + (12 - 8) t
        x = outs[20][0][2]
        self.assertAlmostEqual(x, 20.0 + 4.0 * 2.0, delta=0.3)

    def test_ego_motion_compensation_car_following_ego(self):
        # constant position in ego frame, but moving at 8 m/s in the world -> active
        outs = run(OnlineTracker(), lambda t: [('Car', np.array([15.0 + 8.0 * t, 0.0, -1.0]))], 30)
        self.assertGreater(sum(len(o) for o in outs[10:]), 15)

    def test_activity_gate_off_outputs_parked_car(self):
        cfg = TrackerConfig(activity_gate=False)
        outs = run(OnlineTracker(cfg), lambda t: [('Car', np.array([60.0, -5.0, -1.0]))], 20)
        self.assertGreater(sum(len(o) for o in outs), 10)

    def test_class_is_fixed_after_first_output(self):
        def pts(t):
            return [('Car' if t < 2.0 else 'Scooter', np.array([20.0 + 12.0 * t, 3.5, -1.0]))]
        outs = run(OnlineTracker(), pts, 40)
        classes = {o[1] for frame in outs for o in frame}
        self.assertEqual(classes, {'Car'})

    def test_online_prefix_property(self):
        """Outputs up to frame k must not depend on frames after k (strict online)."""
        sim = simulate('moving', n_frames=80, seed=3)

        def outputs(frames):
            tr = OnlineTracker()
            return [tr.step(f['timestamp_ns'], f['T_world_ego'], f['dets'], f['duplicate']) for f in frames]

        full = outputs(sim['frames'])
        prefix = outputs(sim['frames'][:50])
        self.assertEqual(full[:50], prefix)

    def test_reset_clears_state(self):
        tr = OnlineTracker()
        run(tr, lambda t: [('Car', np.array([20.0 + 12.0 * t, 3.5, -1.0]))], 20)
        tr.reset()
        self.assertEqual(tr.tracks, [])
        self.assertEqual(tr.next_id, 1)

    def test_synthetic_tracker_beats_detector_only(self):
        sim = simulate('moving', n_frames=150, seed=1)
        gt = {'S01': [f['gt'] for f in sim['frames']]}
        tr = OnlineTracker()
        pred_trk = [tr.step(f['timestamp_ns'], f['T_world_ego'], f['dets'], f['duplicate']) for f in sim['frames']]
        n = iter(range(10 ** 9))
        pred_det = [[(str(next(n)), c, *p) for c, p, s in f['dets'] if s >= 0.5] for f in sim['frames']]
        s_trk = evaluate(gt, {'S01': pred_trk})['score']
        s_det = evaluate(gt, {'S01': pred_det})['score']
        self.assertGreater(s_trk, s_det + 5)


if __name__ == '__main__':
    unittest.main()


class GateVelocityTest(unittest.TestCase):
    """gate_vel_sig: velocity learned outside the activation range is not trusted (Track02 far-range depth)."""

    @staticmethod
    def compressed_parked_car(t):
        # parked car at world (85, -5); beyond 45 m its measured range is compressed (45 + 0.3 (r - 45)), as the
        # far-range depth cues are on Track02 -> while the ego approaches it seems to move with the ego
        p = np.array([85.0, -5.0, -1.0])
        c = np.array([10.0 * t, 0.0, 0.0])
        d = p - c
        r = float(np.hypot(d[0], d[1]))
        rm = r if r <= 45.0 else 45.0 + 0.3 * (r - 45.0)
        return [('Car', c + d * (rm / r))]

    def test_default_is_off(self):
        self.assertEqual(TrackerConfig().gate_vel_sig, 0.0)
        self.assertEqual(TrackerConfig().gate_vel_zero, 0)

    def test_far_range_velocity_activates_parked_car_without_option(self):
        cfg = TrackerConfig(act_max_range_car=45.0)
        outs = run(OnlineTracker(cfg), self.compressed_parked_car, 70, ego_speed=10.0)
        self.assertGreater(sum(len(o) for o in outs), 5)

    def test_velocity_reinit_at_gate_entry_keeps_parked_car_silent(self):
        cfg = TrackerConfig(act_max_range_car=45.0, gate_vel_sig=8.0, gate_vel_zero=1)
        outs = run(OnlineTracker(cfg), self.compressed_parked_car, 70, ego_speed=10.0)
        self.assertEqual(sum(len(o) for o in outs), 0)

    def test_moving_car_still_activates_after_gate_entry(self):
        cfg = TrackerConfig(act_max_range_car=45.0, gate_vel_sig=8.0, gate_vel_zero=1)
        # oncoming car (-8 m/s) born at 90 m enters the 45 m range at frame 25: it must still be output, at the cost
        # of re-learning its velocity inside the range (~0.8 s: 7 of the 15 in-range frames)
        outs = run(OnlineTracker(cfg), lambda t: [('Car', np.array([90.0 - 8.0 * t, 3.5, -1.0]))], 40, ego_speed=10.0)
        self.assertGreaterEqual(sum(len(o) for o in outs), 5)
        self.assertTrue(all(len(o) == 1 for o in outs[36:]))


class SameClassTest(unittest.TestCase):
    """same_class: a confirmed track may not be updated by a detection of the other class."""

    @staticmethod
    def car_then_scooter_at_car(cfg):
        trk = OnlineTracker(cfg)
        run(trk, lambda t: [('Car', np.array([20.0 + 12.0 * t, 3.5, -1.0]))], 20)
        t = 20 * DT
        T = ego(t)
        p = np.array([20.0 + 12.0 * t, 3.5, -1.0])
        trk.step(int(t * 1e9), T, [('Scooter', transform(inv_T(T), p)[0], 0.9)])
        return [tr for tr in trk.tracks if tr.cls == 'Car'][0]

    def test_default_allows_cross_class_update(self):
        self.assertFalse(TrackerConfig().same_class)
        self.assertEqual(self.car_then_scooter_at_car(TrackerConfig()).tsu, 0)

    def test_same_class_blocks_cross_class_update(self):
        self.assertEqual(self.car_then_scooter_at_car(TrackerConfig(same_class=True)).tsu, 1)


class UnmatchedAssignmentTest(unittest.TestCase):
    def test_occluded_track_is_left_unmatched_instead_of_swapping(self):
        """Frame 278 of S02 in miniature: track A (front car) overlaps the big box strongly, track B (occluded rear
        car) overlaps it weakly and cannot reach the small box. Max-cardinality matching swaps the ids
        (A->small, B->big); with an unmatched cost A keeps the big box and B stays unmatched."""
        from mot.tracker import _assign_with_unmatched
        import numpy as np
        cost = np.array([[0.10, 0.88],          # A: big box, small box
                         [0.72, np.inf]])       # B: big box, (small box not allowed)
        self.assertEqual(_assign_with_unmatched(cost, 0.5), [(0, 0)])

    def test_unmatched_cost_keeps_all_good_pairs(self):
        from mot.tracker import _assign_with_unmatched
        import numpy as np
        cost = np.array([[0.1, np.inf, 0.9], [np.inf, 0.2, np.inf]])
        self.assertEqual(sorted(_assign_with_unmatched(cost, 0.5)), [(0, 0), (1, 1)])


class FlowRhoToleranceTest(unittest.TestCase):
    """flow_rho_k: radial optical-flow motion counts only beyond the network depth's error (Track02 parked cars)."""

    @staticmethod
    def tracker_with_flow(k, samples, v_ego=10.0):
        trk = OnlineTracker(TrackerConfig(flow_rho_k=k))
        trk.v_ego = np.array([v_ego, 0.0])
        tr = type('T', (), {})()
        tr.flow_hist = list(samples)
        return trk, tr

    def test_default_is_off(self):
        self.assertEqual(TrackerConfig().flow_rho_k, 0.0)

    def test_depth_error_sized_rho_is_not_radial_motion(self):
        # parked car: rho -0.25 from a ~10 % network depth error (sig 0.1); 2.5 m/s 'radial motion' at a 10 m/s ego
        s = [(-0.25, 0.1, 0.1)] * 8
        trk, tr = self.tracker_with_flow(0.0, s)
        self.assertAlmostEqual(trk._flow_motion(tr)[1], 2.5)
        trk, tr = self.tracker_with_flow(3.0, s)
        self.assertAlmostEqual(trk._flow_motion(tr)[1], 0.0)

    def test_moving_car_keeps_radial_motion(self):
        # oncoming car: rho +0.9 at the same depth error keeps (0.9 - 0.3) * 10 = 6 m/s
        trk, tr = self.tracker_with_flow(3.0, [(0.9, 0.1, 0.1)] * 8)
        self.assertAlmostEqual(trk._flow_motion(tr)[1], 6.0)

    def test_samples_without_tolerance_are_unchanged(self):
        trk, tr = self.tracker_with_flow(3.0, [(-0.25, 0.1)] * 8)
        self.assertAlmostEqual(trk._flow_motion(tr)[1], 2.5)


class FlowRhoSignedTest(unittest.TestCase):
    """flow_rho_signed: the static rho band follows the network depth's signed (one-sided at range) Dev error."""

    @staticmethod
    def tracker_with_flow(samples, signed=1, k=3.0, v_ego=10.0):
        trk = OnlineTracker(TrackerConfig(flow_rho_k=k, flow_rho_signed=signed))
        trk.v_ego = np.array([v_ego, 0.0])
        tr = type('T', (), {})()
        tr.flow_hist = list(samples)
        return trk, tr

    # car at 43 m: symmetric sig 0.358; signed mu -0.242, s_lo 0.214, s_hi 0.189 -> band [-0.59, +0.38] at k = 3
    FAR = (0.358, -0.242, 0.214, 0.189)

    def test_default_is_off(self):
        self.assertEqual(TrackerConfig().flow_rho_signed, 0)

    def test_oncoming_car_at_range_is_radial_motion(self):
        s = [(0.7, 0.1) + self.FAR] * 8
        trk, tr = self.tracker_with_flow(s, signed=0)
        self.assertAlmostEqual(trk._flow_motion(tr)[1], 0.0)          # 0.7 - 3 * 0.358 < 0
        trk, tr = self.tracker_with_flow(s)
        hi = np.expm1(-0.242 + 3 * 0.189)
        self.assertAlmostEqual(trk._flow_motion(tr)[1], (0.7 - hi) * 10.0)
        self.assertGreater(trk._flow_motion(tr)[1], 3.0)

    def test_compressed_parked_car_stays_static(self):
        # parked car at 43 m read near by the network: rho -0.45 is inside the lower band
        trk, tr = self.tracker_with_flow([(-0.45, 0.1) + self.FAR] * 8)
        self.assertAlmostEqual(trk._flow_motion(tr)[1], 0.0)

    def test_moving_with_ego_beyond_lower_band(self):
        trk, tr = self.tracker_with_flow([(-0.9, 0.1) + self.FAR] * 8)
        lo = np.expm1(-0.242 - 3 * 0.214)
        self.assertAlmostEqual(trk._flow_motion(tr)[1], (lo + 0.9) * 10.0)

    def test_upper_only_mode_keeps_symmetric_negative_side(self):
        # mode 2: rho +0.7 uses the signed upper edge, rho -0.9 keeps |rho| - k sig (0.9 - 1.074 < 0 -> static)
        trk, tr = self.tracker_with_flow([(0.7, 0.1) + self.FAR] * 8, signed=2)
        self.assertAlmostEqual(trk._flow_motion(tr)[1], (0.7 - np.expm1(-0.242 + 3 * 0.189)) * 10.0)
        trk, tr = self.tracker_with_flow([(-0.9, 0.1) + self.FAR] * 8, signed=2)
        self.assertAlmostEqual(trk._flow_motion(tr)[1], 0.0)
        near = (0.024, 0.0, 0.02, 0.04)      # car at 15 m: symmetric 3 sig = 0.072, signed lower edge -0.058
        trk, tr = self.tracker_with_flow([(-0.07, 0.1) + near] * 8, signed=2)
        self.assertAlmostEqual(trk._flow_motion(tr)[1], 0.0)
        trk, tr = self.tracker_with_flow([(-0.07, 0.1) + near] * 8, signed=1)
        self.assertGreater(trk._flow_motion(tr)[1], 0.0)

    def test_samples_without_band_fall_back_to_symmetric(self):
        trk, tr = self.tracker_with_flow([(-0.25, 0.1, 0.1)] * 8)
        self.assertAlmostEqual(trk._flow_motion(tr)[1], 0.0)
        trk, tr = self.tracker_with_flow([(0.9, 0.1, 0.1)] * 8)
        self.assertAlmostEqual(trk._flow_motion(tr)[1], 6.0)


class NetErrBandTest(unittest.TestCase):
    """pipeline.FLOW_NET_ERR shares the lift's sig_net knots (same Dev pairs) and clamps beyond them."""

    def test_knots_match_sig_net(self):
        from mot.pipeline import FLOW_NET_ERR
        from mot.lift import LiftParams
        g = LiftParams().geom
        for cls in ('Car', 'Scooter'):
            self.assertEqual(tuple(FLOW_NET_ERR[cls][0]), tuple(g[cls].sig_net[0]))

    def test_band_interpolates_and_clamps(self):
        from mot.pipeline import net_err_band
        self.assertEqual(net_err_band('Car', 43.3), (-0.242, 0.214, 0.189))
        self.assertEqual(net_err_band('Car', 80.0), (-0.242, 0.214, 0.189))
        self.assertTrue(all(np.isnan(v) for v in net_err_band('Truck', 20.0)))
