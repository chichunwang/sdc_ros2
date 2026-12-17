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


class ReacqGateTest(unittest.TestCase):
    """reacq_*: stricter re-acquisition of a confirmed track after an occlusion (Track01, Test S02 #8)."""

    @staticmethod
    def _track(tsu, hits=5):
        from mot.tracker import Track
        tr = Track(np.array([25.0, 9.0, -1.0]), np.eye(3) * 0.25, 'Scooter', 0.9, 8.0)
        tr.hits, tr.tsu = hits, tsu
        return tr

    def test_default_is_off(self):
        c = TrackerConfig()
        self.assertEqual(c.reacq_gap, 0)
        self.assertEqual(c.reacq_iou_dist, 0.0)

    def test_maha_stage_lateral_and_total_limits(self):
        t = OnlineTracker(TrackerConfig(reacq_gap=5))
        tr = self._track(tsu=8)
        u = np.array([25.0, 9.0]) / np.hypot(25.0, 9.0)          # camera at the origin (cam_w None)
        lat = np.array([-u[1], u[0]])
        ok = lambda d: t._reacq_ok(tr, tr.x[:3] + np.r_[d, 0.0], 'maha')
        self.assertTrue(ok(1.0 * lat + 2.0 * u))       # 1 m across, 2.2 m in total
        self.assertFalse(ok(3.3 * lat + 8.2 * u))      # S02 #8: partial box 8.8 m away
        self.assertFalse(ok(2.6 * lat))                # another scooter beside the prediction
        self.assertFalse(ok(0.5 * lat + 4.5 * u))      # along the ray but beyond reacq_dist

    def test_short_gap_and_tentative_tracks_unchanged(self):
        t = OnlineTracker(TrackerConfig(reacq_gap=5))
        far = np.array([0.0, 6.0, 0.0])
        self.assertTrue(t._reacq_ok(self._track(tsu=4), self._track(tsu=4).x[:3] + far, 'maha'))
        self.assertTrue(t._reacq_ok(self._track(tsu=8, hits=2), self._track(tsu=8).x[:3] + far, 'maha'))

    def test_iou_stage_cap(self):
        tr = self._track(tsu=10)
        jump = tr.x[:3] + np.array([-20.0, 0.0, 0.0])         # parked-car track taking a box 20 m nearer
        self.assertTrue(OnlineTracker(TrackerConfig(reacq_gap=5))._reacq_ok(tr, jump, 'maha') is False)
        self.assertTrue(OnlineTracker(TrackerConfig(reacq_gap=5, reacq_iou_dist=8.0))._reacq_ok(tr, tr.x[:3] + np.array([5.0, 0.0, 0.0]), 'iou'))
        self.assertFalse(OnlineTracker(TrackerConfig(reacq_gap=5, reacq_iou_dist=8.0))._reacq_ok(tr, jump, 'iou'))


class AssignmentOrderTest(unittest.TestCase):
    def test_invalid_inactive_pair_cannot_block_an_active_neighbour(self):
        t = OnlineTracker(TrackerConfig(maha_lat_inactive=1.5))
        t.tracks = [ReacqGateTest._track(0) for _ in range(3)]
        t.tracks[1].x[:3] = [25., 0., -1.]
        t.tracks[2].x[:3] = [25., 3.8, -1.]
        t.tracks[2].active = True
        # A 1.6 m jump to the inactive track is cheaper but inadmissible.
        args = ([1, 2], [1], [None, np.array([25., 1.6, -1.])], [None, np.eye(3)],
                [None, 'Scooter'], [], {}, 'maha')
        self.assertEqual(t._associate(*args), [])
        t.cfg.gate_before_assignment = 1
        self.assertEqual(t._associate(*args), [(2, 1)])
        t.tracks[2].active = False
        self.assertEqual(t._associate(*args), [])

    def test_old_track_cannot_steal_overlapping_box(self):
        t = OnlineTracker(TrackerConfig(reacq_gap=5, reacq_iou_dist=8., unmatched_iou=.5))
        t.tracks = [ReacqGateTest._track(8), ReacqGateTest._track(0)]
        t.tracks[0].x[0] += 9.
        t.tracks[0].P[:3,:3] = np.eye(3)*4.
        box = (0., 0., 30., 40.)
        args = ([0, 1], [0], [t.tracks[1].x[:3]], [np.eye(3)], ['Scooter'],
                [box], {0: box, 1: (4., 0., 34., 40.)}, 'iou')
        self.assertEqual(t._associate(*args), [])
        t.cfg.gate_before_assignment = 1
        self.assertEqual(t._associate(*args), [(1, 0)])
        t.cfg.reacq_gap = 0
        self.assertEqual(t._associate(*args), [(0, 0)])


class MahaLatInactiveTest(unittest.TestCase):
    """maha_lat_inactive: a not yet released track refuses a side-shifted 3D-stage detection (Track01, S02 #16)."""

    def test_default_is_off(self):
        self.assertEqual(TrackerConfig().maha_lat_inactive, 0.0)

    def test_inactive_only(self):
        from mot.tracker import Track
        t = OnlineTracker(TrackerConfig(maha_lat_inactive=1.5))
        tr = Track(np.array([45.0, 14.0, -1.0]), np.eye(3) * 0.25, 'Scooter', 0.9, 8.0)
        tr.hits = 30
        u = np.array([45.0, 14.0]) / np.hypot(45.0, 14.0); lat = np.r_[-u[1], u[0], 0.0]
        self.assertFalse(t._lat_ok_inactive(tr, tr.x[:3] + 2.4 * lat))
        self.assertTrue(t._lat_ok_inactive(tr, tr.x[:3] + 1.0 * lat + 3.0 * np.r_[u, 0.0]))
        tr.active = True
        self.assertTrue(t._lat_ok_inactive(tr, tr.x[:3] + 2.4 * lat))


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


class SplitReversalTest(unittest.TestCase):
    """split_reversal_k: a heading reversal at speed starts a new output ID; steady motion keeps one ID."""

    def _walk(self, reverse_at=None, k=10):
        cfg = TrackerConfig(split_reversal_k=k)
        def pts(t):
            if reverse_at is None or t < reverse_at:
                y = 8.0 - 5.0 * t                       # 5 m/s to the right
            else:
                y = 8.0 - 5.0 * reverse_at + 5.0 * (t - reverse_at)   # then 5 m/s back to the left
            return [('Car', np.array([25.0, y, -1.0]))]
        return run(OnlineTracker(cfg), pts, 80, ego_speed=0.0)

    def test_default_is_off(self):
        self.assertEqual(TrackerConfig().split_reversal_k, 0)

    def test_min_hits_blocks_an_early_reversal(self):
        def pts(t):
            y = 8.0 - 5.0 * t if t < 4.0 else -12.0 + 5.0 * (t - 4.0)
            return [('Car', np.array([25.0, y, -1.0]))]
        off = run(OnlineTracker(TrackerConfig()), pts, 80, ego_speed=0.0)
        gated = run(OnlineTracker(TrackerConfig(split_reversal_k=10, split_reversal_min_hits=1000)), pts, 80,
                    ego_speed=0.0)
        self.assertEqual(off, gated)       # the gate blocks every split: identical output, IDs included

    def test_steady_crossing_keeps_one_id(self):
        outs = self._walk()
        self.assertEqual({o[0] for f in outs for o in f}, {'1'})

    def test_reversal_starts_a_new_id_and_keeps_the_old_rows(self):
        outs = self._walk(reverse_at=4.0)
        ids = [f[0][0] for f in outs if f]
        self.assertEqual(ids[0], '1')
        self.assertGreaterEqual(len(set(ids)), 2)
        first_new = next(i for i, v in enumerate(ids) if v != '1')
        self.assertTrue(all(v == '1' for v in ids[:first_new]))
        self.assertTrue(all(v != '1' for v in ids[first_new:]))   # never switches back


class HeadingHoldTest(unittest.TestCase):
    """Low-speed heading hold: centre offset from the last reliable heading, widened by distance travelled."""

    def _track(self, cfg, v, sig=0.1, cls='Car'):
        from mot.tracker import Track
        tr = Track(np.zeros(3), np.eye(3), cls, 0.9, 1.0)
        tr.x = np.array([20.0, 0.0, 0.0, v[0], v[1]])
        tr.P = np.eye(5) * sig ** 2
        return tr

    def test_default_off_keeps_slow_track_unshifted(self):
        trk = OnlineTracker(TrackerConfig(heading_offset=True))
        tr = self._track(trk.cfg, (5.0, 0.0))
        trk._heading_shift(tr, np.array([20.0, 0.0, 0.0]), np.zeros(3))
        self.assertIsNone(tr.head_hold)
        tr.x[3:5] = (0.3, 0.0)
        z = np.array([20.0, 0.0, 0.0])
        np.testing.assert_array_equal(trk._heading_shift(tr, z, np.zeros(3)), z)

    def test_gate_passing_output_identical_with_hold(self):
        z, cam = np.array([20.0, 0.0, 0.0]), np.zeros(3)
        a = OnlineTracker(TrackerConfig(heading_offset=True))
        b = OnlineTracker(TrackerConfig(heading_offset=True, heading_hold=5.0))
        ta, tb = self._track(a.cfg, (0.0, 5.0)), self._track(b.cfg, (0.0, 5.0))
        np.testing.assert_array_equal(a._heading_shift(ta, z, cam), b._heading_shift(tb, z, cam))
        self.assertAlmostEqual(tb.head_hold[0], np.pi / 2)

    def test_stopped_side_view_keeps_offset(self):
        # Car crossing the ray (side view): delta = half_width - off_end = -0.9 m while moving.
        trk = OnlineTracker(TrackerConfig(heading_offset=True, heading_hold=5.0))
        z, cam = np.array([20.0, 0.0, 0.0]), np.zeros(3)
        tr = self._track(trk.cfg, (0.0, 5.0), sig=0.05)
        moving = trk._heading_shift(tr, z, cam)
        tr.x[3:5] = (0.0, 0.2)        # stopped at the same place
        stopped = trk._heading_shift(tr, z, cam)
        self.assertAlmostEqual(moving[0], 19.1, places=6)
        # Expectation over a 0.014 rad heading std at the |cos| kink: 1.8 * 0.014 * sqrt(2/pi) = 0.02 m.
        self.assertAlmostEqual(stopped[0], moving[0], delta=0.03)

    def test_expectation_matches_sampling(self):
        from mot.tracker import expected_abs_cos_sin
        rng = np.random.default_rng(0)
        for mu, sig in ((0.3, 0.0), (1.2, 0.2), (0.0, 0.7), (2.0, 3.0)):
            phi = mu + sig * rng.standard_normal(400000)
            ec, es = expected_abs_cos_sin(mu, sig)
            self.assertAlmostEqual(ec, np.abs(np.cos(phi)).mean(), delta=0.006)
            self.assertAlmostEqual(es, np.abs(np.sin(phi)).mean(), delta=0.006)

    def test_long_travel_tends_to_unknown_heading(self):
        trk = OnlineTracker(TrackerConfig(heading_offset=True, heading_hold=5.0))
        z, cam = np.array([20.0, 0.0, 0.0]), np.zeros(3)
        tr = self._track(trk.cfg, (0.0, 5.0), sig=0.05)
        trk._heading_shift(tr, z, cam)
        tr.x[:2] += (0.0, 200.0)      # far from where the heading was set: uniform heading
        tr.x[3:5] = (0.0, 0.2)
        out = trk._heading_shift(tr, z, cam)
        expected = 2 / np.pi * (1.8 + 0.9) - 1.8
        self.assertAlmostEqual(out[0] - 20.0, expected, delta=0.02)

    def test_variant_validation(self):
        from mot import pipeline
        with self.assertRaises(ValueError):
            pipeline.variant('t1_21d+heading_hold=-1')
        cfg = pipeline.variant('t1_22a')
        self.assertEqual(cfg.tracker.heading_hold, 5.0)
        self.assertEqual(pipeline.variant('t1_22b').tracker.heading_hold_cls, 'Car')

    def test_class_filter(self):
        trk = OnlineTracker(TrackerConfig(heading_offset=True, heading_hold=5.0, heading_hold_cls='Car'))
        z, cam = np.array([20.0, 0.0, 0.0]), np.zeros(3)
        tr = self._track(trk.cfg, (0.0, 5.0), sig=0.05, cls='Scooter')
        self.assertEqual(tr.cls, 'Scooter')
        trk._heading_shift(tr, z, cam)
        tr.x[3:5] = (0.0, 0.2)
        np.testing.assert_array_equal(trk._heading_shift(tr, z, cam), z)


class HeadingSoftTest(unittest.TestCase):
    """Soft heading: offset averaged over the velocity-direction uncertainty, no speed gate."""

    def _track(self, v, P, cls='Car'):
        from mot.tracker import Track
        tr = Track(np.zeros(3), np.eye(3), cls, 0.9, 1.0)
        tr.x = np.array([20.0, 0.0, 0.0, v[0], v[1]])
        tr.P = np.eye(5)
        tr.P[3:5, 3:5] = P
        return tr

    def test_new_track_gets_unknown_heading_average(self):
        trk = OnlineTracker(TrackerConfig(heading_offset=True, heading_soft=1))
        z, cam = np.array([20.0, 0.0, 0.0]), np.zeros(3)
        out = trk._heading_shift(self._track((0.0, 0.0), np.eye(2)), z, cam)
        self.assertAlmostEqual(out[0] - 20.0, 2 / np.pi * 2.7 - 1.8, places=3)

    def test_confident_velocity_matches_point_estimate(self):
        trk = OnlineTracker(TrackerConfig(heading_offset=True, heading_soft=1))
        z, cam = np.array([20.0, 0.0, 0.0]), np.zeros(3)
        out = trk._heading_shift(self._track((0.0, 8.0), np.eye(2) * 1e-6), z, cam)
        self.assertAlmostEqual(out[0], 19.1, delta=0.005)

    def test_offset_continuous_in_speed(self):
        trk = OnlineTracker(TrackerConfig(heading_offset=True, heading_soft=1))
        z, cam = np.array([20.0, 0.0, 0.0]), np.zeros(3)
        xs = [trk._heading_shift(self._track((0.0, s), np.eye(2)), z, cam)[0] for s in np.linspace(0.1, 6, 120)]
        self.assertLess(np.abs(np.diff(xs)).max(), 0.05)
        self.assertGreater(xs[0], xs[-1])     # side-on offset grows as the heading becomes certain

    def test_hold_used_when_more_certain(self):
        trk = OnlineTracker(TrackerConfig(heading_offset=True, heading_soft=1, heading_hold=5.0))
        z, cam = np.array([20.0, 0.0, 0.0]), np.zeros(3)
        tr = self._track((0.0, 8.0), np.eye(2) * 0.01)
        moving = trk._heading_shift(tr, z, cam)
        tr.x[3:5] = (0.0, 0.1)
        stopped = trk._heading_shift(tr, z, cam)
        self.assertAlmostEqual(stopped[0], moving[0], delta=0.01)

    def test_class_filter_and_variants(self):
        from mot import pipeline
        trk = OnlineTracker(TrackerConfig(heading_offset=True, heading_soft=1, heading_soft_cls='Car'))
        z, cam = np.array([20.0, 0.0, 0.0]), np.zeros(3)
        np.testing.assert_array_equal(trk._heading_shift(self._track((0.0, 0.5), np.eye(2), 'Scooter'), z, cam), z)
        self.assertEqual(pipeline.variant('t1_23b').tracker.heading_soft_cls, 'Car')
        with self.assertRaises(ValueError):
            pipeline.variant('t1_21d+heading_soft=2')
