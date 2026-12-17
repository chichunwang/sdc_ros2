"""Tests for masked depth, observation direction and causal flow coasting."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from mot.gap_motion import CloudFrame, GapFusion, PointTrack, fused_offset
from mot.lift import sample_depth
from mot.pipeline import variant
from mot.tracker import OnlineTracker


class Track01MotionTest(TestCase):
    def test_semantic_depth_falls_back_when_foreground_is_sparse(self):
        d = np.full((10, 10), 50.)
        lab = np.zeros_like(d, dtype=np.uint8)
        d[3:7] = 12.
        lab[3:7] = 13
        d[3:5] = 10.
        box = (0, 0, 10, 10)
        self.assertEqual(sample_depth(d, box, (10, 10), labels=lab), 11.)
        lab[4:] = 255
        self.assertEqual(sample_depth(d, box, (10, 10), labels=lab), 12.)

    def test_direction_only_relaxes_an_active_tracks_extra_gate(self):
        tr = SimpleNamespace(hits=10, tsu=6, active=False, x=np.array([25., 0., 0., 0., 0.]),
                             hist=[(i, np.array([25., i, 0.])) for i in range(3)])
        tracker = OnlineTracker(variant('t1_10u').tracker)
        z = np.array([25., 6., 0.])
        self.assertFalse(tracker._reacq_ok(tr, z, 'maha'))
        tr.active = True
        self.assertTrue(tracker._reacq_ok(tr, z, 'maha'))
        self.assertFalse(tracker._reacq_ok(tr, np.array([25., -6., 0.]), 'maha'))

    def test_median_and_insufficient_support(self):
        pts = np.tile([2., 1., .5], (8, 1))
        pts[-1] = [120., 0., 0.]
        np.testing.assert_allclose(fused_offset(pts, np.array([1., 1.]), 2.), [.5, 0.])
        for bad in [pts[:5], pts*10, np.full_like(pts, np.nan), np.arange(24).reshape(8, 3)-11]:
            np.testing.assert_array_equal(fused_offset(bad, np.zeros(2), 2.), [0., 0.])

    def test_missing_output_clears_anchor_and_duplicates_do_not_add_flow(self):
        g = GapFusion()
        tr = SimpleNamespace(out_id='1', tsu=0, box=(1., 2., 3., 4.))
        tracker = SimpleNamespace(tracks=[tr], cfg=variant('t1_10v').tracker)
        frame = SimpleNamespace(T_ref_ego=np.eye(4), duplicate=True)
        row = ('1', 'Car', 12., 1., 0.)
        self.assertEqual(g.apply(frame, 1, 1, tracker, [row]), [row])
        with patch.object(CloudFrame, 'corners', return_value=None):
            tr.tsu = 1
            self.assertEqual(g.apply(frame, 1, 1, tracker, [row]), [row])
            self.assertIn('1', g.paths)
            g.apply(frame, 1, 1, tracker, [])
            self.assertFalse(g.paths or g.anchors)
            self.assertEqual(g.apply(frame, 1, 1, tracker, [row]), [row])

    def test_projection_and_previous_position_do_not_share_storage(self):
        c = SimpleNamespace(width=4, height=4, K=np.eye(3), D=np.zeros(5), T_cam_ego=np.eye(4))
        f = SimpleNamespace(T_ref_ego=np.eye(4), calib=c)
        fr = CloudFrame(f, np.ones((4,4))*3, None)
        np.testing.assert_allclose(fr.points(np.array([[1.,2.]])), [[3.,6.,3.]])
        with patch.object(CloudFrame, 'corners', return_value=None):
            xy = np.array([1., 2.])
            p = PointTrack(fr, None, xy)
            xy[:] = 0
            np.testing.assert_array_equal(p.origin, [1., 2.])

    def test_cloud_ramp_counts_only_new_frames(self):
        obs = SimpleNamespace(frame=SimpleNamespace(duplicate=False), image=None)
        pixels = np.zeros((6, 1, 2))
        obs.corners = lambda box: pixels
        obs.points = lambda p: np.zeros((6, 3))
        tr = PointTrack(obs, None, np.zeros(2), horizon=5)
        obs.points = lambda p: np.tile([1., 0., 0.], (6, 1))
        with patch('cv2.calcOpticalFlowPyrLK', return_value=(pixels, np.ones(6), None)):
            for n in range(1, 7):
                for duplicate in (False, True):
                    obs.frame.duplicate = duplicate
                    delta = tr.advance(obs, obs, np.zeros(2), 2.)
                    np.testing.assert_allclose(delta, [min(.5, n / (5 + n)), 0.])

    def test_optional_modes(self):
        for v in ['gap_motion', 'lift.semantic_depth=1', 'reacq_direction=1']:
            with self.assertRaises(ValueError):
                variant(v)
        self.assertFalse(variant('t1_10m').gap_motion)
        self.assertTrue(variant('t1_10v').gap_motion)
        self.assertFalse(variant('t1_10v').gap_ramp)
        self.assertTrue(variant('t1_10w').gap_ramp)
