"""Strict-online check on real data: outputs for frames < k must not change when later frames exist."""
import itertools
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@unittest.skipUnless((ROOT / 'outputs/cache/det/yolo11x_1440/M02.json').exists(), 'detection cache missing')
class PipelineOnlineTest(unittest.TestCase):
    def test_prefix_outputs_identical(self):
        import numpy as np
        from mot.dataset import DATASETS
        from mot.detect import load_cache
        from mot.pipeline import variant, run_sequence
        names = ['default', 'selfcal', 'selfcal+lift.selfcal_ref=net']
        if (ROOT / 'outputs/cache/depth/depthpro/M02.npz').exists():
            names.append('selfcal+pro=Scooter')
        for name in names:
            with self.subTest(variant=name):
                cfg = variant(name)
                _, dets = load_cache(ROOT / 'outputs/cache/det' / cfg.det_tag / 'M02.json')
                z = np.load(ROOT / 'outputs/cache/depth' / cfg.depth_tag / 'M02.npz')
                depth = dict(zip(z['ids'], z['depth']))
                pro = None
                if cfg.lift.pro_classes:
                    z = np.load(ROOT / 'outputs/cache/depth' / cfg.pro_tag / 'M02.npz')
                    pro = dict(zip(z['ids'], z['depth']))
                k = 80
                full = [out for _, _, out, _ in run_sequence(DATASETS['02'], 'development', 'M02', cfg, dets, depth, pro)]
                # prefix run: the inputs of later frames are removed entirely
                ids = sorted(dets)[:k]
                cut = lambda d: None if d is None else {i: d[i] for i in ids}  # noqa: E731
                gen = run_sequence(DATASETS['02'], 'development', 'M02', cfg, cut(dets), cut(depth), cut(pro))
                prefix = [out for _, _, out, _ in itertools.islice(gen, k)]
                self.assertEqual(full[:k], prefix)
                self.assertGreater(sum(len(o) for o in prefix), 0)


@unittest.skipUnless((ROOT / 'outputs/cache/det/yolo11x_1440/S01.json').exists(), 'Track01 detection cache missing')
class StaticCameraOnlineTest(unittest.TestCase):
    """Same prefix check on the static-camera sequence S01 (inference only), where the image-motion cue,
    the hold rule and the heading-aware offset are actually exercised."""

    def test_prefix_outputs_identical_static(self):
        import numpy as np
        from mot.dataset import DATASETS
        from mot.detect import load_cache
        from mot.pipeline import variant, run_sequence
        names = ['selfcal+img=suffice,hold+headoff']
        if (ROOT / 'outputs/cache/det/yolo11x_1440_tta/S01.json').exists() and (ROOT / 'outputs/cache/depth/moge2/S01.npz').exists() and (ROOT / 'outputs/cache/seg/m2f_cs/S01.npz').exists():
            names.extend(['t1_18d', 't1_18e'])
        if (ROOT / 'outputs/cache/seg/m2f_cs/S01.npz').exists():
            names.append('rider_mode=require+rider_min_ratio=0.5+unmatched_iou=0.5+act_max_range=55+ego_radial_kappa=0.1'
                         '+img=hold+seg=m2f_cs+xwait=1')
        for name in names:
            with self.subTest(variant=name):
                cfg = variant(name)
                _, dets = load_cache(ROOT / 'outputs/cache/det' / cfg.det_tag / 'S01.json')
                z = np.load(ROOT / 'outputs/cache/depth' / cfg.depth_tag / 'S01.npz')
                depth = dict(zip(z['ids'], z['depth']))
                seg = None
                if cfg.seg_tag:
                    z = np.load(ROOT / 'outputs/cache/seg' / cfg.seg_tag / 'S01.npz')
                    seg = dict(zip(z['ids'], z['labels']))
                k = 120
                full = [out for _, _, out, _ in run_sequence(DATASETS['01'], 'test', 'S01', cfg, dets, depth, None, seg)]
                ids = sorted(dets)[:k]
                cut = (lambda d: None if d is None else {i: d[i] for i in ids})
                gen = run_sequence(DATASETS['01'], 'test', 'S01', cfg, cut(dets), cut(depth), None, cut(seg))
                prefix = [out for _, _, out, _ in itertools.islice(gen, k)]
                self.assertEqual(full[:k], prefix)
                self.assertGreater(sum(len(o) for o in prefix), 0)


if __name__ == '__main__':
    unittest.main()
