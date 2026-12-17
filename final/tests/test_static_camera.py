"""Track01 (static camera) options: fast two-edge image-motion test, short-gap coasting, capture-lag output.

The real-data prefix tests use local S01/S02 detection, depth and segmentation caches.
"""
import unittest
from pathlib import Path

import numpy as np

from mot.tracker import OnlineTracker, TrackerConfig

ROOT = Path(__file__).resolve().parents[1]
FX, CX = 1040.18, 720.04


def samples(x1s, x2s, dt=0.1, z=25.0):
    T = np.eye(4)
    return [(k * dt, 0.5 * (a + b), 60.0, z, T, a, b, 0.0) for k, (a, b) in enumerate(zip(x1s, x2s))]


class EdgesFastTest(unittest.TestCase):
    def setUp(self):
        self.tr = OnlineTracker(TrackerConfig(img_mode='hold,fast'))
        self.tr.fx, self.tr.cx = FX, CX

    def test_steady_crossing_is_moving(self):
        # 5 m/s at 25 m: ~21 px per frame, both edges
        x1 = [400 + 21 * k for k in range(4)]
        self.assertTrue(self.tr._edges_fast(samples(x1, [a + 120 for a in x1])))

    def test_single_jump_to_neighbour_is_not_moving(self):
        x1 = [400, 400, 430, 430]           # one 30 px jump, otherwise still (box hops to an adjacent rider)
        self.assertFalse(self.tr._edges_fast(samples(x1, [a + 40 for a in x1])))

    def test_one_edge_only_is_not_moving(self):
        x1 = [400 + 21 * k for k in range(4)]   # occluder sliding over the left edge
        self.assertFalse(self.tr._edges_fast(samples(x1, [700] * 4)))

    def test_slow_is_not_moving(self):
        x1 = [400 + 3 * k for k in range(4)]    # 3 px / frame at 25 m = 0.7 m/s
        self.assertFalse(self.tr._edges_fast(samples(x1, [a + 120 for a in x1])))

    def test_border_box_is_not_used(self):
        x1 = [0, 0, 0, 0]
        self.assertFalse(self.tr._edges_fast(samples(x1, [100 + 21 * k for k in range(4)])))


class BorderEntryTest(unittest.TestCase):
    def setUp(self):
        self.tr = OnlineTracker(TrackerConfig(img_mode='hold,fast', img_border_n=3))
        self.tr.fx, self.tr.cx = FX, CX

    def test_entering_from_left_is_moving(self):
        self.assertTrue(self.tr._border_entry(samples([0, 0, 0], [30 + 21 * k for k in range(3)])))

    def test_entering_from_right_is_moving(self):
        W = 2 * CX
        self.assertTrue(self.tr._border_entry(samples([W - 30 - 21 * k for k in range(3)], [W] * 3)))

    def test_parked_truncated_box_is_not_moving(self):
        self.assertFalse(self.tr._border_entry(samples([0, 0, 0], [60, 61, 60])))

    def test_single_jump_is_not_moving(self):
        self.assertFalse(self.tr._border_entry(samples([0, 0, 0], [40, 40, 80])))

    def test_box_off_the_border_is_not_used(self):
        self.assertFalse(self.tr._border_entry(samples([10, 31, 52], [130, 151, 172])))

    def test_image_motion_uses_it_only_when_enabled(self):
        tr = type('Tr', (), {})()
        tr.ibox = samples([0, 0, 0], [30 + 21 * k for k in range(3)])
        self.tr.T_we = np.eye(4)
        self.assertEqual(self.tr.image_motion(tr), 'moving')
        off = OnlineTracker(TrackerConfig(img_mode='hold,fast'))
        off.fx, off.cx, off.T_we = FX, CX, np.eye(4)
        self.assertIsNone(off.image_motion(tr))


@unittest.skipUnless((ROOT / 'outputs/cache/seg/m2f_cs/S01.npz').exists(), 'S01 caches missing')
class CapturePosGeomTest(unittest.TestCase):
    """geom_static=cappos: capture-time position constants, frame-time error tables, only while the ego is static."""

    def test_cappos_mixes_position_and_tables(self):
        from mot.lift import GEOM_SETS
        fr, cp, mx = GEOM_SETS['frame'](), GEOM_SETS['cap'](), GEOM_SETS['cappos']()
        for c in fr:
            for k in ('kappa', 'h_ground', 'off', 'H', 's_net', 'b_net'):
                self.assertEqual(getattr(mx[c], k), getattr(cp[c], k))
            for k in ('sig_ground', 'sig_height', 'sig_net', 's_pro', 'b_pro', 'sig_pro'):
                self.assertEqual(getattr(mx[c], k), getattr(fr[c], k))

    def test_variant_keeps_default_lift(self):
        from mot.pipeline import variant
        base, v = variant('img=hold'), variant('img=hold+geom_static=cappos')
        self.assertIsNone(base.lift_static)
        self.assertEqual(v.lift, base.lift)
        self.assertEqual(v.lift_static.geom['Scooter'].b_net, -0.087)
        self.assertEqual(v.lift_static.use, v.lift.use)


class DepthVariantTest(unittest.TestCase):
    """depth=<tag>: other network-depth cache; only the net-cue constants change, the flow conversion keeps DAv2's."""

    def test_net_constants_swapped(self):
        from mot.lift import GEOM_SETS, NET_SETS
        from mot.pipeline import variant
        base, v = variant('img=hold'), variant('img=hold+depth=moge2')
        self.assertEqual(v.depth_tag, 'moge2')
        self.assertIsNone(base.flow_geom)
        for c in ('Car', 'Scooter'):
            self.assertEqual(v.lift.geom[c].s_net, NET_SETS['moge2']['frame'][c]['s_net'])
            self.assertEqual(v.lift.geom[c].H, base.lift.geom[c].H)
            self.assertEqual(v.lift.geom[c].sig_height, base.lift.geom[c].sig_height)
            self.assertEqual(v.flow_geom[c].s_net, GEOM_SETS['frame']()[c].s_net)

    def test_static_set_uses_capture_fit(self):
        from mot.lift import GEOM_SETS, NET_SETS
        from mot.pipeline import variant
        v = variant('img=hold+geom_static=cappos+depth=moge2')
        for c in ('Car', 'Scooter'):
            self.assertEqual(v.lift_static.geom[c].b_net, NET_SETS['moge2']['cap'][c]['b_net'])
            self.assertEqual(v.lift_static.geom[c].off, GEOM_SETS['cappos']()[c].off)
            self.assertEqual(v.lift.geom[c].b_net, NET_SETS['moge2']['frame'][c]['b_net'])


class CueBiasTest(unittest.TestCase):
    """lift.cue_bias_n: per-sequence bias of each cue against the other two, added as fusion variance (weights only)."""

    def test_consistent_cues_add_nothing_and_biased_cue_loses_weight(self):
        from mot.lift import CueBias, LiftParams, fuse
        p = LiftParams(cue_bias_n=30)
        cb = CueBias(p)
        self.assertEqual(cb.var('Scooter'), {})
        cb.update([('Scooter', dict(ground=20.0, height=20.0, net=20.0))] * 50)
        self.assertTrue(all(v < 1e-12 for v in cb.var('Scooter').values()))
        cb2 = CueBias(p)
        cb2.update([('Scooter', dict(ground=20.0, height=22.0, net=20.0))] * 200)
        ex = cb2.var('Scooter')
        self.assertGreater(ex['height'], ex['ground'])
        cues = dict(ground=20.0, height=22.0, net=20.0)
        z0, _ = fuse(cues, 'Scooter', p)
        z1, _ = fuse(cues, 'Scooter', p, ex)
        self.assertLess(abs(z1 - 20.0), abs(z0 - 20.0))     # the biased height cue pulls less

    def test_class_filter(self):
        from mot.lift import CueBias, LiftParams
        cb = CueBias(LiftParams(cue_bias_n=30, cue_bias_cls='Scooter'))
        cb.update([('Scooter', dict(ground=20.0, height=22.0, net=20.0))] * 20)
        self.assertEqual(cb.var('Car'), {})
        self.assertIn('height', cb.var('Scooter'))


class ExposureTest(unittest.TestCase):
    """Synthetic crossing with integer release and capture times, including repeated images."""

    def test_crossing_uses_each_exposure_without_changing_association(self):
        trackers = [OnlineTracker(TrackerConfig(activity_gate=False)) for _ in range(2)]
        errors = [[], []]
        origin = 1_700_000_000_000_000_123
        for i in range(40):
            ts = origin + i * 100_000_000
            # A capture 40 ms after one nominal frame can be reused 60 ms before the next.
            lag = [60, 20, -40, 60, 50][i % 5] * 1_000_000
            dup = i % 5 == 3
            if not dup:
                last_lag = lag
            p = [24., -12. + 6. * (ts - lag - origin) * 1e-9, -0.8]
            rows = []
            for j, tr in enumerate(trackers):
                o = tr.step(ts, np.eye(4), [('Car', p, .9)], duplicate=dup, out_ts_ns=ts + last_lag,
                            capture_ts_ns=ts - lag if j else None)
                rows.append([x[:2] for x in o])
                if i >= 10:
                    self.assertEqual(len(o), 1)
                    errors[j].append(o[0][3] - (-12. + 0.6 * i))
            self.assertEqual(*rows)
            a, b = (tr.tracks[0] for tr in trackers)
            np.testing.assert_array_equal(a.x, b.x)
            np.testing.assert_array_equal(a.P, b.P)
            self.assertGreater(np.linalg.eigvalsh(b.report.P).min(), 0.)
        self.assertLess(np.mean(np.abs(errors[1])), 0.05)
        self.assertLess(np.mean(np.abs(errors[1])), np.mean(np.abs(errors[0])) / 3)

    def test_synchronised_clocks_and_exit_to_moving_ego(self):
        tr = OnlineTracker(TrackerConfig(activity_gate=False, min_hits=1))
        for i in range(8):
            ts = i * 100_000_000
            tr.step(ts, np.eye(4), [('Car', [24., i * .3, -.8], .9)], capture_ts_ns=ts)
            t = tr.tracks[0]
            np.testing.assert_array_equal(t.report.x, t.x)
            np.testing.assert_array_equal(t.report.P, t.P)
        tr.step(ts + 100_000_000, np.eye(4), [])
        self.assertIsNone(t.report)
        tr.reset()
        self.assertFalse(tr.tracks)

    def test_do_not_compensate_time_twice(self):
        from mot.pipeline import variant
        with self.assertRaises(ValueError):
            variant('assume_static_start')
        with self.assertRaises(ValueError):
            variant('meas_t=camfr+out_t=exposure')
        with self.assertRaises(ValueError):
            variant('lift.report_scatter=1')
        with self.assertRaises(ValueError):
            variant('report_lat=0.5')
        with self.assertRaises(ValueError):
            variant('out_t=exposure+report_lat=0')

    def test_initial_exposure_matches_the_recorded_recipe(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from mot.pipeline import TRACK01_VARIANTS, run_sequence, variant

        cal = SimpleNamespace(T_cam_ego=np.eye(4), K=np.eye(3), D=None)
        fr = SimpleNamespace(is_start=True, id='frame', pose_ts_ns=1_000_000_000,
                             timestamp_ns=1_080_000_000, camera_timestamp_ns=1_030_000_000,
                             duplicate=False, T_ref_ego=np.eye(4), calib=cal)
        for name in ('t1_10g', 't1_10h', 't1_10i', 't1_10j', 't1_10k', 't1_10l', 't1_10m'):
            with self.subTest(name=name), patch('mot.pipeline.iter_frames', return_value=[fr]), \
                    patch('mot.pipeline.lift_frame', return_value=[]), patch('mot.pipeline.OnlineTracker') as tracker:
                cfg = variant(name)
                self.assertEqual(cfg.timing, variant(TRACK01_VARIANTS[name]).timing)
                next(run_sequence(None, 'test', 'S', cfg, {fr.id: []}, None, seg={}))
                first_capture = tracker.return_value.step.call_args.kwargs['capture_ts_ns']
                self.assertEqual(first_capture, fr.camera_timestamp_ns if name == 't1_10g' else fr.timestamp_ns)

    def test_bearing_uses_only_reliable_boxes(self):
        from types import SimpleNamespace
        from mot.pipeline import report_lat_scale, variant
        cfg = variant('t1_10j')
        cal = SimpleNamespace(width=1440, height=928)
        m = SimpleNamespace(score=.9, cls='Car', box=(50., 300., 220., 480.), rider=False)
        self.assertEqual(report_lat_scale(m, cfg, cal), .5)
        self.assertEqual(report_lat_scale(m, variant('t1_10h'), cal), 1.)
        m.cls = 'Scooter'
        self.assertEqual(report_lat_scale(m, cfg, cal), 1.)
        m.rider = True
        self.assertEqual(report_lat_scale(m, cfg, cal), .5)
        m.score = .4
        self.assertEqual(report_lat_scale(m, cfg, cal), 1.)
        m.score, m.box = .9, (3., 300., 220., 480.)
        self.assertEqual(report_lat_scale(m, cfg, cal), 1.)

    def test_bearing_preserves_depth_and_vertical_noise_on_a_slope(self):
        from mot.tracker import _report_covariance
        up = np.array([0., -.6, .8])
        ray = np.array([1., 0., 0.])
        lat = np.cross(up, ray)
        R = _report_covariance(20.*ray, np.eye(3), np.zeros(3), 8., .5, up)
        np.testing.assert_allclose(R @ up, up)
        np.testing.assert_allclose(R @ ray, 8.*ray)
        np.testing.assert_allclose(R @ lat, .25*lat)
        self.assertGreater(np.linalg.eigvalsh(R).min(), 0.)

    def test_depth_disagreement_preserves_original_measurement_and_lateral_precision(self):
        from mot.lift import _fusion, LiftParams
        from mot.tracker import _report_covariance
        params = LiftParams(report_scatter=1)
        for cues in (dict(net=20.), dict(net=20., ground=20.1, height=19.9)):
            self.assertEqual(_fusion(cues, 'Car', params)[2], 1.)
        for cues in (dict(net=12., ground=20.), dict(net=12., ground=20., height=19.9)):
            z, sig, scale = _fusion(cues, 'Car', params)
            self.assertEqual((z, sig, 1.), _fusion(cues, 'Car', LiftParams()))
            self.assertGreater(scale, 1.)
            c = np.array([2., -1., 0.])
            ray = np.array([.8, .6, 0.])
            lat = np.array([-.6, .8, 0.])
            R = _report_covariance(c + z * ray, np.eye(3), c, scale)
            self.assertAlmostEqual(ray @ R @ ray, scale)
            np.testing.assert_allclose(R @ lat, lat)
            self.assertAlmostEqual(R[2, 2], 1.)

    def test_bad_depth_does_not_move_the_report_as_far_or_change_the_primary_track(self):
        from mot.synthetic import default_camera
        cam = default_camera()
        camera = (cam['T_cam_ego'], cam['K'], None)
        tr = OnlineTracker(TrackerConfig(activity_gate=False, gate=100.))
        for i in range(10):
            bad = i == 9
            det = ('Car', [20. - 4. * bad, 0., -.2], .9, np.eye(3), None, False, 0., None, 20. if bad else 1.)
            ts = i * 100_000_000
            out = tr.step(ts, np.eye(4), [det], cam=camera, capture_ts_ns=ts)
        self.assertEqual(len(tr.tracks), 1)
        self.assertLess(abs(out[0][2] - 20.), abs(tr.tracks[0].x[0] - 20.) / 5)

    def test_reinitialisation_discards_the_previous_report(self):
        tr = OnlineTracker(TrackerConfig(activity_gate=False, gate=100., robust_d2=2.))
        for i, x in enumerate((25., 19.)):
            ts = i * 100_000_000
            tr.step(ts, np.eye(4), [('Car', [x, 0., -.2], .9, np.eye(3))], capture_ts_ns=ts - 50_000_000)
        self.assertEqual(len(tr.tracks), 1)
        t = tr.tracks[0]
        self.assertEqual(t.report.x[0], 19.)
        self.assertEqual(t.report.x[3], 0.)
        self.assertAlmostEqual(t.report.P[0, 3], .05 * tr.cfg.sig_v0 ** 2)


class ReportStepTest(unittest.TestCase):
    def test_only_velocity_innovation_is_bounded(self):
        from mot.tracker import _FrameEstimate
        t = 1_700_000_000_000_000_123
        r = _FrameEstimate(np.array([0., 0., 1., 20., 0.]), np.eye(5))
        r.release_position(1, t, 8.)
        r.x[0] = 2.
        np.testing.assert_array_equal(r.release_position(2, t+100_000_000, 8.), r.x[:3])
        r.x[:] = [7., 4., 2., 0., 0.]
        np.testing.assert_allclose(r.release_position(3, t+200_000_000, 8.), [4.48, .64, 2.])
        np.testing.assert_array_equal(r.x, [7., 4., 2., 0., 0.])
        np.testing.assert_array_equal(r.P, np.eye(5))
        # The next step uses the published centre, not the hidden posterior.
        np.testing.assert_allclose(r.release_position(4, t+250_000_000, 8.), [4.72, .96, 2.])
        np.testing.assert_array_equal(r.release_position(6, t+450_000_000, 8.), r.x[:3])

    def test_reinitialization_and_nonincreasing_time(self):
        from mot.tracker import _FrameEstimate
        r = _FrameEstimate(np.zeros(5), np.eye(5))
        r.release_position(1, 10, 8.)
        r.x[0] = 6.
        self.assertEqual(r.release_position(2, 10, 8.)[0], 6.)
        r.x[0] = 12.
        new = _FrameEstimate.from_capture(r, 0., np.eye(3))
        self.assertEqual(new.release_position(3, 11, 8.)[0], 12.)

    def test_recipe_only_changes_output(self):
        from mot.pipeline import variant
        m, q = variant('t1_10m'), variant('t1_10q')
        self.assertEqual(q.tracker.report_step_limit, 1)
        q.tracker.report_step_limit = 0
        self.assertEqual(q, m)
        r = variant('t1_10r')
        self.assertEqual(r.tracker.report_step_limit, 2)
        r.tracker.report_step_limit = 0
        self.assertEqual(r, m)
        s = variant('t1_10s')
        self.assertEqual(s.tracker.report_step_limit, 3)
        s.tracker.report_step_limit = 0
        self.assertEqual(s, m)
        for recipe in ('report_step_limit=1', 'out_t=exposure+report_step_limit=4',
                       'out_t=exposure+report_step_limit=1+sig_v0=0'):
            with self.assertRaises(ValueError):
                variant(recipe)

    def test_partial_box_uses_previous_aspects_and_both_image_edges(self):
        from types import SimpleNamespace
        tracker = OnlineTracker(TrackerConfig())
        tracker.cx = 720.
        tr = SimpleNamespace(box=(300., 150., 360., 180.), aspect_hist=[2., 2., 2., 2.])
        self.assertFalse(tracker._partial_box(tr))
        tr.box = (300., 150., 325., 180.)
        tr.aspect_hist[-1] = 25./30.
        self.assertTrue(tracker._partial_box(tr))
        tr.aspect_hist = tr.aspect_hist[-3:]
        self.assertFalse(tracker._partial_box(tr))
        for left in (2., 1379.):
            tr.box = (left, 150., left + 60., 180.)
            self.assertTrue(tracker._partial_box(tr))

    def test_recovery_converges_and_stops_limiting(self):
        from mot.tracker import _FrameEstimate
        r = _FrameEstimate(np.zeros(5), np.eye(5))
        r.release_position(1, 0, 8., arm_next=True)
        r.x[0] = 1.3
        self.assertAlmostEqual(r.release_position(2, 100_000_000, 8., arm_next=False)[0], .8)
        self.assertAlmostEqual(r.release_position(3, 200_000_000, 8., arm_next=False)[0], 1.3)
        self.assertIsNone(r.last_release)
        r.x[0] = 5.
        self.assertEqual(r.release_position(4, 300_000_000, 8., arm_next=False)[0], 5.)


class ReportMotionTest(unittest.TestCase):
    def test_combined_motion_and_lateral_noise(self):
        from mot.pipeline import variant
        k, m, p = (variant(name) for name in ('t1_10k', 't1_10m', 't1_10p'))
        self.assertEqual(p.tracker, m.tracker)
        self.assertEqual(p.noise, k.noise)
        self.assertEqual(p.noise.report_lat, .5)
        self.assertEqual(p.lift, k.lift)

    def test_clock_and_window(self):
        from mot.pipeline import variant
        for recipe in ('report_motion_n=5', 'out_t=exposure+report_motion_n=2',
                       'out_t=exposure+report_motion_n=-1'):
            with self.assertRaises(ValueError):
                variant(recipe)
        i, m = variant('t1_10i'), variant('t1_10m')
        self.assertEqual(m.tracker.report_motion_n, 5)
        m.tracker.report_motion_n = 0
        self.assertEqual(m.tracker, i.tracker)

    def test_drift_is_bounded_and_cannot_change_velocity_or_precision(self):
        from mot.tracker import _FrameEstimate
        epoch = 1_700_000_000_000_000_123
        shifts = []
        for v in (0., 1.5, 1.e6):
            report = _FrameEstimate(np.zeros(5), np.eye(5))
            for age in (1, 3, 6):
                report.x[0] = v * (age-1) * .1
                report.remember(age, epoch + (age-1) * 100_000_000, 5)
            before = report.x.copy()
            report.adjust_prediction(7, .1, 5, 3.)
            np.testing.assert_array_equal(report.x[1:], before[1:])
            np.testing.assert_array_equal(report.P, np.eye(5))
            shifts.append(report.x[0] - before[0])
        self.assertEqual(shifts[0], 0.)
        self.assertAlmostEqual(shifts[1], .1 * 3. * .5 / 4.)
        self.assertLess(abs(shifts[2]), 1e-6)

    def test_stale_and_incomplete_history_does_not_move_state(self):
        from mot.tracker import _FrameEstimate
        report = _FrameEstimate(np.zeros(5), np.eye(5))
        for age in (1, 2, 3):
            report.x[0] = .1 * age
            report.remember(age, age*100_000_000, 5)
        before = report.x.copy()
        report.adjust_prediction(4, .1, 5, 3.)
        np.testing.assert_array_equal(report.x, before)
        report.remember(4, 400_000_000, 5)
        report.adjust_prediction(10, .1, 5, 3.)
        np.testing.assert_array_equal(report.x, before)
        report.remember(10, 1_000_000_000, 5)
        self.assertEqual(len(report.samples), 1)

    def test_no_repeat_or_miss_can_add_a_measurement(self):
        trackers = [OnlineTracker(TrackerConfig(activity_gate=False, report_motion_n=n)) for n in (0, 5)]
        for i in range(15):
            ts = i * 100_000_000
            det = [('Car', [20., .02*i*i, -.3], .95, np.eye(3)*.2)] if i != 13 else []
            out = [t.step(ts, np.eye(4), det, duplicate=i == 12, capture_ts_ns=ts) for t in trackers]
            self.assertEqual([o[:2] for o in out[0]], [o[:2] for o in out[1]])
            a, b = (t.tracks[0] for t in trackers)
            np.testing.assert_array_equal(a.x, b.x)
            np.testing.assert_array_equal(a.P, b.P)
            np.testing.assert_array_equal(a.report.P, b.report.P)
            self.assertFalse(a.report.samples)
            self.assertLessEqual(len(b.report.samples), 6)
            if i in (12, 13):
                self.assertEqual(b.report.samples[-1][1], 1_100_000_000)
        self.assertNotEqual(a.report.x[1], b.report.x[1])
        self.assertEqual([s[0] for s in b.report.samples], [10, 11, 12, 15])


class BoundedCoastTest(unittest.TestCase):
    """Exercise the real predict, match, output and reacquisition path."""

    def setUp(self):
        self.tr = OnlineTracker(TrackerConfig(assoc='iou', img_mode='fast', activity_gate=False,
                                              coast_static=5, coast_rms=2.))
        self.cam = (np.array([[0., -1., 0., 0.], [0., 0., -1., 0.], [1., 0., 0., 0.], [0., 0., 0., 1.]]),
                    np.array([[FX, 0., CX], [0., FX, 464.], [0., 0., 1.]]), np.zeros(5))
        self.det = [('Scooter', [25., 0., -.8], .95, np.eye(3) * .02, (690., 450., 750., 530.))]
        for i in range(10):
            self.seen = self.frame(i, self.det)
        self.track = self.tr.tracks[0]
        self.track.active = True  # isolate the reporting policy from motion classification
        self.assertEqual(len(self.seen), 1)
        self.assertTrue(self.tr._coast_ok(self.track))

    def frame(self, i, det=(), dup=False, dx=0.):
        T = np.eye(4)
        T[0, 3] = dx
        ts = i * 100_000_000
        return self.tr.step(ts, T, det, duplicate=dup, cam=self.cam, capture_ts_ns=ts)

    def test_repeated_image_counts_towards_horizon_and_match_restarts_it(self):
        for i in range(10, 15):
            self.assertEqual(self.frame(i, dup=i == 12), self.seen)
        self.assertEqual(self.frame(15), [])
        self.assertEqual(self.track.tsu, 5)
        self.assertEqual(self.track.hits, 10)
        self.assertEqual(self.frame(16, self.det), self.seen)
        self.assertEqual(self.frame(17), self.seen)

    def test_reject_uncertain_report_even_if_primary_state_is_precise(self):
        self.track.report.P[0, 0] = 5.
        self.assertEqual(self.frame(10), [])
        self.assertLess(np.trace(self.track.P[:3, :3]), 4.)

    def test_no_prediction_when_view_changes_or_box_leaves(self):
        self.assertEqual(self.frame(10, dx=.5), [])
        self.track.box = (0., 450., 60., 530.)
        self.assertEqual(self.frame(11), [])

    def test_no_new_identity_or_activation_on_miss(self):
        self.track.active = False
        self.assertEqual(self.frame(10), [])
        self.track.active, self.track.last_out = True, False
        self.assertEqual(self.frame(11), [])


class ExitWidthTest(unittest.TestCase):
    def setUp(self):
        from mot.tracker import Track
        self.camera = (np.array([[0., -1., 0., 0.], [0., 0., -1., 0.], [1., 0., 0., 0.], [0., 0., 0., 1.]]),
                       np.array([[1000., 0., 720.], [0., 1000., 464.], [0., 0., 1.]]), np.zeros(5))
        self.tr = OnlineTracker(TrackerConfig(assoc='iou', img_mode='fast', exit_width_n=3))
        self.tr.T_we = np.eye(4)
        self.tr.cx, self.tr.cam_h = 720., 928.
        self.obj = Track([20., 0., 0.], np.eye(3), 'Car', .9, 5.)
        self.obj.active = True
        self.obj.out_id = '1'

    def history(self, side=1):
        self.obj.ibox = []
        self.obj.box_z = 20.
        for i in range(3):
            self.obj.age = i+1
            u = 720 + side*(530+i*35)
            self.tr._push_ibox(self.obj, i*100_000_000, (u-100, 400., u+100, 485.), np.eye(4))
        self.obj.age = 4

    def correct(self, x1, x2):
        z = np.array([20., -(.5*(x1+x2)-720.)*.02, 0.])
        return self.tr._exit_center(self.obj, z, [x1, 400., x2, 485.], self.camera, np.eye(4))

    def test_mirrored_half_boxes_at_equal_depth(self):
        for sign, edges in [(1, (1340., 1440.)), (-1, (0., 100.))]:
            self.history(sign)
            np.testing.assert_allclose(self.correct(*edges), [20., -sign*14.4, 0.], atol=1e-7)

    def test_not_stationary_entering_complete_or_just_born(self):
        self.history()
        np.testing.assert_allclose(self.correct(0., 100.), [20., 13.4, 0.])
        np.testing.assert_allclose(self.correct(1300., 1400.), [20., -12.6, 0.])
        self.obj.ibox = [self.obj.ibox[-1]] * 3
        np.testing.assert_allclose(self.correct(1340., 1440.), [20., -13.4, 0.])
        self.obj.ibox = self.obj.ibox[:2]
        np.testing.assert_allclose(self.correct(1340., 1440.), [20., -13.4, 0.])

    def test_reject_stale_or_changed_view(self):
        self.history()
        self.obj.age = 9
        np.testing.assert_allclose(self.correct(1340., 1440.), [20., -13.4, 0.])
        self.obj.age = 4
        self.tr.T_we[0, 3] = .5
        np.testing.assert_allclose(self.correct(1340., 1440.), [20., -13.4, 0.])

    def test_combined_variant_is_an_isolated_change(self):
        from mot.pipeline import variant
        i, j, k, alt = [variant('t1_10' + name) for name in 'ijkl']
        self.assertEqual(k.tracker, i.tracker)
        self.assertEqual(k.noise, j.noise)
        self.assertEqual(k.lift, i.lift)
        self.assertEqual(alt.tracker.exit_width_n, 3)
        alt.tracker.exit_width_n = 0
        self.assertEqual(alt, k)
        with self.assertRaises(ValueError):
            variant('exit_width_n=3')


class StaticOnlinePrefixTest(unittest.TestCase):
    """Outputs of the Track01 candidate for frames < k must not change when later frames exist (S01, real data)."""

    def test_prefix_equals_full(self):
        v = ('rider_mode=require+rider_min_ratio=0.5+unmatched_iou=0.5+act_max_range=55+ego_radial_kappa=0.1'
             '+img=hold,fast+seg=m2f_cs+xwait=1+out_t=lagstatic+coast_static=3+geom_static=cappos'
             '+same_class=1+depth=moge2+act_max_range_car=45+lift.cue_bias_n=30+lift.cue_bias_cls=Scooter'
             '+img_border_n=3')
        self.check_prefix(v, 'S01', 150)

    def test_exposure_and_bounded_gaps(self):
        for seq in ('S01', 'S02'):
            for v in ('t1_10h', 't1_10i', 't1_10j', 't1_10k', 't1_10l', 't1_10m',
                      't1_10n', 't1_10o', 't1_10p', 't1_10q', 't1_10r', 't1_10s',
                      't1_10t', 't1_10u', 't1_10v', 't1_10w'):
                with self.subTest(seq=seq, v=v):
                    self.check_prefix(v, seq, 190)

    def test_deep_vision_variants(self):
        for seq in ('S01', 'S02'):
            for recipe, kind in [('t1_10x', 'dino'), ('t1_10y', 'mask'), ('t1_10z', 'mask')]:
                with self.subTest(seq=seq, recipe=recipe):
                    path = ROOT / 'outputs/cache/track01_vision' / kind / seq / 'manifest.json'
                    if not path.exists():
                        self.skipTest('Missing ' + str(path))
                    self.check_prefix(recipe, seq, 190)

    def test_reappearance_variants(self):
        from mot.pipeline import variant
        from mot.vision import vision_kind
        for seq in ('S01', 'S02'):
            for key in 'abcdefghi':
                recipe = 't1_11' + key
                with self.subTest(seq=seq, recipe=recipe):
                    kind = vision_kind(variant(recipe))
                    if kind and not (ROOT / 'outputs/cache/track01_vision' / kind / seq / 'manifest.json').exists():
                        self.skipTest('Missing ' + kind + ' cache')
                    self.check_prefix(recipe, seq, 190)

    def test_class_depth_variants(self):
        from mot.pipeline import variant
        for seq, n in [('S01', 281), ('S02', 317)]:
            for suffix in 'jklmnop':
                recipe = 't1_11' + suffix
                with self.subTest(seq=seq, recipe=recipe):
                    cache = ROOT / 'outputs/cache'
                    if not (cache / 'track01_vision/mask' / seq / 'manifest.json').exists():
                        self.skipTest('Missing instance masks')
                    tag = variant(recipe).scooter_depth_tag
                    if tag and not (cache / 'depth' / tag / (seq + '.npz')).exists():
                        self.skipTest('Missing ' + tag + ' cache')
                    self.check_prefix(recipe, seq, n)

    def check_prefix(self, v, seq, k):
        import itertools
        from mot.dataset import DATASETS
        from mot.detect import load_cache
        from mot.pipeline import load_scooter_depth, load_seg, run_sequence, variant
        cfg = variant(v)
        cache = ROOT / 'outputs/cache'
        det_file = cache / 'det' / cfg.det_tag / (seq + '.json')
        depth_file = cache / 'depth' / cfg.depth_tag / (seq + '.npz')
        seg_file = cache / 'seg' / cfg.seg_tag / (seq + '.npz')
        if not all(p.exists() for p in (det_file, depth_file, seg_file)):
            self.skipTest(f'{seq} caches missing for {v}')
        _, dets = load_cache(det_file)
        with np.load(depth_file) as z:
            depth = dict(zip(z['ids'], z['depth']))
        seg = load_seg(cfg, seq)
        aux = load_scooter_depth(cfg, seq)
        full = [out for _, _, out, _ in run_sequence(DATASETS['01'], 'test', seq, cfg, dets, depth, seg=seg,
                                                     scooter_depth=aux)]
        ids = sorted(dets)[:k]
        cut = lambda d: {i: d[i] for i in ids}  # noqa: E731
        gen = run_sequence(DATASETS['01'], 'test', seq, cfg, cut(dets), cut(depth), seg=cut(seg),
                           scooter_depth=cut(aux) if aux is not None else None)
        prefix = [out for _, _, out, _ in itertools.islice(gen, k)]
        self.assertEqual(full[:k], prefix)
        self.assertGreater(sum(len(o) for o in prefix), 0)


if __name__ == '__main__':
    unittest.main()
