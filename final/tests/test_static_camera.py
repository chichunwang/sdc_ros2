"""Track01 (static camera) options: fast two-edge image-motion test, short-gap coasting, capture-lag output.

The real-data prefix test needs the S01 caches (det / depth / seg); it is skipped when they are missing.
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


class StaticOnlinePrefixTest(unittest.TestCase):
    """Outputs of the Track01 candidate for frames < k must not change when later frames exist (S01, real data)."""

    def test_prefix_equals_full(self):
        import itertools
        import sys
        sys.path.insert(0, str(ROOT))
        from mot.dataset import DATASETS
        from mot.detect import load_cache
        from mot.pipeline import run_sequence, variant
        v = ('rider_mode=require+rider_min_ratio=0.5+unmatched_iou=0.5+act_max_range=55+ego_radial_kappa=0.1'
             '+img=hold,fast+seg=m2f_cs+xwait=1+out_t=lagstatic+coast_static=3+geom_static=cappos'
             '+same_class=1+depth=moge2+act_max_range_car=45+lift.cue_bias_n=30+lift.cue_bias_cls=Scooter'
             '+img_border_n=3')
        cfg = variant(v)
        _, dets = load_cache(ROOT / 'outputs/cache/det' / cfg.det_tag / 'S01.json')
        z = np.load(ROOT / 'outputs/cache/depth' / cfg.depth_tag / 'S01.npz')
        depth = dict(zip(z['ids'], z['depth']))
        k = 150
        full = [out for _, _, out, _ in run_sequence(DATASETS['01'], 'test', 'S01', cfg, dets, depth)]
        ids = sorted(dets)[:k]
        cut = lambda d: {i: d[i] for i in ids}  # noqa: E731
        gen = run_sequence(DATASETS['01'], 'test', 'S01', cfg, cut(dets), cut(depth))
        prefix = [out for _, _, out, _ in itertools.islice(gen, k)]
        self.assertEqual(full[:k], prefix)
        self.assertGreater(sum(len(o) for o in prefix), 0)


if __name__ == '__main__':
    unittest.main()
