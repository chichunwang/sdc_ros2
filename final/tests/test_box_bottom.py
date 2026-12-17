"""mot/box_bottom.py and the out_dyn fusion weight (pipeline.dyn_offset)."""
import unittest

import numpy as np

from mot.box_bottom import seg_bottom
from mot.lift import LiftParams, Measurement, _fuse_vals
from mot.pipeline import dyn_offset


class SegBottomTest(unittest.TestCase):
    def test_boundary_and_sides(self):
        lab = np.full((200, 300), 10, np.uint8)          # sky / other
        lab[120:] = 0                                      # road from row 120
        lab[60:130, 100:200] = 13                          # car body down to row 129 (left half)
        lab[130:134, 150:200] = 13                         # right half reaches row 133
        out = seg_bottom(lab, (100, 60, 200, 135), 'Car')
        self.assertAlmostEqual(out['seg_left'], 130., delta=1)
        self.assertAlmostEqual(out['seg_right'], 134., delta=1)
        self.assertGreater(out['seg_frac'], .9)

    def test_no_ground_below_gives_nothing(self):
        lab = np.full((200, 300), 10, np.uint8)
        lab[60:200, 100:200] = 13                          # body runs into another object, never onto road
        self.assertEqual(seg_bottom(lab, (100, 60, 200, 135), 'Car')['seg_n'], 0)


class DynWeightTest(unittest.TestCase):
    def setUp(self):
        self.lp = LiftParams()
        cues = dict(ground=30., height=31., net=26.)
        vals = list(cues.items())
        z, w, lz = _fuse_vals(vals, 'Car', self.lp)
        self.W = w[:2].sum()
        self.m = Measurement('Car', .9, (600., 450., 700., 500.), np.array([z + 1., 0., -1.]), z, cues, .05)
        self.row = dict(y2=500., flow_y=497., cut=0, occluded=0, net_target=.9, net_fg=0, s_ground=-.35,
                        s_height=-.45)

    def test_pair_weight_and_direction(self):
        off = dyn_offset(self.m, self.row, self.lp, np.zeros(3), 'apply')
        sc = 3. * .5 * (.35 / 30. + .45 / 31.)
        self.assertAlmostEqual(self.row['dyn_scale'], 1. / (1. + self.W * sc * sc), places=9)
        self.assertLess(self.row['dyn_dz'], 0.)            # less weight on the far geometric pair: towards net
        self.assertLess(off[0], 0.)

    def test_fallbacks(self):
        for change in (dict(net_target=.3), dict(net_fg=1), dict(occluded=1), dict(flow_y=np.nan)):
            row = dict(self.row, **change)
            self.assertIsNone(dyn_offset(self.m, row, self.lp, np.zeros(3), 'apply'))
        self.assertIsNone(dyn_offset(self.m, dict(self.row), self.lp, np.zeros(3), 'zero'))


if __name__ == '__main__':
    unittest.main()
