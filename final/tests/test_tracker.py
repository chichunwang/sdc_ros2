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
