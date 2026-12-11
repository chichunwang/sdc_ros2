import unittest

import numpy as np

from mot.hota import ALPHAS, evaluate


def gt_obj(i, xyz, cls='Car', status='TRACK'):
    return dict(id=i, cls=cls, xyz=np.array(xyz, float), status=status)


class HotaTest(unittest.TestCase):
    def run_one(self, gt_frames, pr_frames):
        return evaluate({'S01': gt_frames}, {'S01': pr_frames})

    def test_alphas(self):
        self.assertEqual(len(ALPHAS), 19)
        self.assertAlmostEqual(ALPHAS[0], 0.05)
        self.assertAlmostEqual(ALPHAS[-1], 0.95)

    def test_perfect(self):
        gt = [[gt_obj(1, [10, 0, 0])] for _ in range(4)]
        pr = [[('7', 'Car', 10, 0, 0)] for _ in range(4)]
        r = self.run_one(gt, pr)['Car']
        self.assertAlmostEqual(r['HOTA'], 1.0)
        self.assertAlmostEqual(r['DetA'], 1.0)
        self.assertAlmostEqual(r['AssA'], 1.0)

    def test_id_switch_halfway_slide_example(self):
        gt = [[gt_obj(1, [10, 0, 0])] for _ in range(4)]
        pr = [[(tid, 'Car', 10, 0, 0)] for tid in ('7', '7', '9', '9')]
        r = self.run_one(gt, pr)['Car']
        self.assertAlmostEqual(r['DetA'], 1.0)
        self.assertAlmostEqual(r['AssA'], 0.5)
        self.assertAlmostEqual(r['HOTA'], np.sqrt(0.5))

    def test_two_metre_offset(self):
        # s = 1 - 2/4 = 0.5 -> matched for alpha <= 0.5 (10 of 19 thresholds)
        gt = [[gt_obj(1, [10, 0, 0])] for _ in range(3)]
        pr = [[('a', 'Car', 12, 0, 0)] for _ in range(3)]
        r = self.run_one(gt, pr)['Car']
        self.assertAlmostEqual(r['HOTA'], 10 / 19)

    def test_false_positive_halves_deta(self):
        gt = [[gt_obj(1, [10, 0, 0])] for _ in range(2)]
        pr = [[('a', 'Car', 10, 0, 0), ('b', 'Car', 40, 5, 0)] for _ in range(2)]
        r = self.run_one(gt, pr)['Car']
        self.assertAlmostEqual(r['DetA'], 0.5)
        self.assertAlmostEqual(r['AssA'], 1.0)

    def test_prediction_on_ignore_is_not_fp(self):
        gt = [[gt_obj(1, [10, 0, 0]), gt_obj(2, [30, 3, 0], status='IGNORE')] for _ in range(3)]
        pr = [[('a', 'Car', 10, 0, 0), ('b', 'Car', 30, 3, 0)] for _ in range(3)]
        r = self.run_one(gt, pr)['Car']
        self.assertAlmostEqual(r['HOTA'], 1.0)

    def test_missed_ignore_is_not_fn(self):
        gt = [[gt_obj(1, [10, 0, 0]), gt_obj(2, [30, 3, 0], status='IGNORE')] for _ in range(3)]
        pr = [[('a', 'Car', 10, 0, 0)] for _ in range(3)]
        self.assertAlmostEqual(self.run_one(gt, pr)['Car']['HOTA'], 1.0)

    def test_wrong_class_cannot_match(self):
        gt = [[gt_obj(1, [10, 0, 0], cls='Car'), gt_obj(2, [20, 0, 0], cls='Scooter')] for _ in range(2)]
        pr = [[('a', 'Scooter', 10, 0, 0), ('b', 'Scooter', 20, 0, 0)] for _ in range(2)]
        r = self.run_one(gt, pr)
        self.assertAlmostEqual(r['Car']['HOTA'], 0.0)
        self.assertAlmostEqual(r['Scooter']['DetA'], 0.5)
        self.assertAlmostEqual(r['score'], 100 * (0 + r['Scooter']['HOTA']) / 2)

    def test_scope_filter_drops_both_sides(self):
        gt = [[gt_obj(1, [10, 0, 0]), gt_obj(2, [-5, 0, 0])] for _ in range(2)]
        pr = [[('a', 'Car', 10, 0, 0), ('z', 'Car', 90, 0, 0)] for _ in range(2)]
        scope = lambda seq, xyz: (xyz[:, 0] >= 0) & (xyz[:, 0] <= 80)
        self.assertAlmostEqual(evaluate({'S': gt}, {'S': pr}, scope)['Car']['HOTA'], 1.0)

    def test_ignore_radius_is_fixed_two_metres(self):
        # official rule: an unprotected prediction within 2 m of an IGNORE object is removed at every alpha
        gt = [[gt_obj(1, [10, 0, 0]), gt_obj(2, [30, 3, 0], status='IGNORE')] for _ in range(3)]
        near = [[('a', 'Car', 10, 0, 0), ('b', 'Car', 31.9, 3, 0)] for _ in range(3)]
        far = [[('a', 'Car', 10, 0, 0), ('b', 'Car', 32.1, 3, 0)] for _ in range(3)]
        self.assertAlmostEqual(self.run_one(gt, near)['Car']['HOTA'], 1.0)
        self.assertAlmostEqual(self.run_one(gt, far)['Car']['DetA'], 0.5)

    def test_ignore_is_same_class_only(self):
        gt = [[gt_obj(1, [10, 0, 0]), gt_obj(2, [30, 3, 0], cls='Scooter', status='IGNORE')] for _ in range(2)]
        pr = [[('a', 'Car', 10, 0, 0), ('b', 'Car', 30, 3, 0)] for _ in range(2)]
        self.assertAlmostEqual(self.run_one(gt, pr)['Car']['DetA'], 0.5)

    def test_track_has_priority_over_ignore(self):
        # one prediction 0.5 m from a TRACK (s = 0.875) and 0.5 m from an IGNORE object:
        # protected (TP) while alpha <= 0.875; above that it is unprotected and absorbed (not an FP)
        gt = [[gt_obj(1, [10, 0, 0]), gt_obj(2, [11, 0, 0], status='IGNORE')] for _ in range(2)]
        pr = [[('a', 'Car', 10.5, 0, 0)] for _ in range(2)]
        r = self.run_one(gt, pr)['Car']
        low = ALPHAS <= 0.875
        np.testing.assert_allclose(r['DetA_alpha'][low], 1.0)
        np.testing.assert_allclose(r['absorbed'][low], 0)
        np.testing.assert_allclose(r['absorbed'][~low], 2)
        np.testing.assert_allclose(r['FP'], 0)

    def test_ignore_absorbs_one_to_one(self):
        gt = [[gt_obj(2, [30, 3, 0], status='IGNORE')] for _ in range(2)]
        pr = [[('a', 'Car', 30, 3, 0), ('b', 'Car', 30.5, 3, 0)] for _ in range(2)]
        r = self.run_one(gt, pr)['Car']
        self.assertTrue(np.all(r['FP'] == 2))


if __name__ == '__main__':
    unittest.main()
