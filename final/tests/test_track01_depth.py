"""Separate depth networks must stay paired with their own calibration and input frames."""
import unittest
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np

from mot.lift import CAR, SCOOTER, NET_SETS, lift_frame
from mot.pipeline import TRACK01_VARIANTS, load_scooter_depth, run_sequence, variant
from mot.vision import instance_sampler
from scripts.run_track import input_files


class ClassDepthTest(unittest.TestCase):
    def test_frame_and_capture_calibration_are_independent(self):
        reference = variant('t1_10z')
        for recipe, model in [('t1_11l', 'ma_depth'), ('t1_11k', 'ma_point')]:
            cfg = variant(recipe)
            self.assertEqual(cfg.scooter_depth_tag, model)
            for timing, p, ref in [('frame', cfg.lift, reference.lift),
                                   ('cap', cfg.lift_static, reference.lift_static)]:
                self.assertEqual(p.geom[CAR], ref.geom[CAR])
                target = asdict(ref.geom[SCOOTER])
                target.update(NET_SETS[model][timing][SCOOTER])
                self.assertEqual(asdict(p.geom[SCOOTER]), target)
        self.assertIsNone(load_scooter_depth(reference, 'unread'))
        self.assertEqual(asdict(reference), asdict(variant('t1_10z')))

    def test_reject_wrong_or_ambiguous_configuration(self):
        for recipe in ('scooter_depth=ma_depth', 'depth=moge2+scooter_depth=bad',
                       'depth=moge2+scooter_depth=', 'depth=moge2+scooter_depth=ma_point+cues=height',
                       TRACK01_VARIANTS['t1_10v'] + '+scooter_depth=ma_depth'):
            with self.subTest(recipe=recipe), self.assertRaises(ValueError):
                variant(recipe)
        with self.assertRaises(ValueError):
            next(run_sequence(None, 'test', 'S', variant(''), {}, {}, scooter_depth={}))

    def test_mask_and_fallback_use_the_same_class_source(self):
        c = SimpleNamespace(width=1440, height=928, K=np.array([[1000., 0., 720.], [0., 1000., 464.],
                                                                [0., 0., 1.]]),
                            D=np.zeros(5), T_cam_ego=np.eye(4))
        p = variant('t1_11l').lift
        raw = np.array([[400., 470., 500., 570., .81, 2.], [660., 500., 740., 600., .94, 3.]])
        primary = np.full((464, 720), 18.)
        extra = np.full_like(primary, 32.)
        extra[:, :350] = 19.
        mask = np.ones((100, 80), bool)
        mask[:, 40:] = False
        bundle = dict(boxes=raw[1:], bits=np.packbits(mask))
        for fraction, expected in [(.5, 19.), (.8, 25.5), (None, 25.5)]:
            fn = instance_sampler(bundle, primary, c, fraction, extra) if fraction else None
            ms = lift_frame(raw, c, primary, p, instance_sample=fn, scooter_map=extra)
            values = {m.cls: m.cues['net'] for m in ms}
            for cls, z in ((CAR, 18.), (SCOOTER, expected)):
                g = p.geom[cls]
                self.assertAlmostEqual(values[cls], g.s_net * z + g.b_net)

    def test_files_for_both_models_are_hashed(self):
        cfg = variant('t1_11m')
        files = [path for path in input_files(cfg, '01', 'test') if path.parent.parent.name == 'depth']
        self.assertEqual({(p.parent.name, p.stem) for p in files},
                         {(tag, seq) for tag in ('moge2', 'ma_depth') for seq in ('S01', 'S02')})
        self.assertEqual(cfg.tracker.report_step_limit, 3)
        self.assertEqual(variant('t1_11p').tracker.report_step_limit, 0)
        self.assertEqual(variant('t1_11o').tracker.reacq_gap, 0)


if __name__ == '__main__':
    unittest.main()
