"""Cross-check against the official Local Evaluator; skipped when the dataset is not present."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mot.devset import DEV_SOLUTION, load_solution, score_submission
from mot.geometry import project
from mot.submission import write_submission


@unittest.skipUnless(DEV_SOLUTION.exists(), 'Development GT not available')
class OfficialMetricTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('official_metric', DEV_SOLUTION.parent / 'metric.py')
        cls.metric = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.metric)
        cls.ids, cls.gt, cls.calibs = load_solution()

    def official(self, path):
        import pandas as pd
        sol = pd.read_csv(DEV_SOLUTION, dtype=str, keep_default_na=False)
        sub = pd.read_csv(path, dtype=str, keep_default_na=False)
        return self.metric.score(sol, sub, 'Id')

    def test_noisy_gt_with_ignore_predictions_matches_official(self):
        rng = np.random.default_rng(1)
        frames = []
        for fid, objs in zip(self.ids, self.gt['M02']):
            out = []
            for o in objs:
                if o['status'] == 'TRACK' or rng.random() < 0.5:
                    x = np.add(o['xyz'], rng.normal(0, 1.0, 3))
                    out.append(('%s%s' % (o['status'][0], o['id']), o['cls'], *map(float, x)))
            frames.append((fid, out))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'sub.csv'
            write_submission(path, frames)
            self.assertAlmostEqual(score_submission(path)['score'], self.official(path), places=9)

    def test_distorted_projection_matches_official(self):
        c = self.calibs['M02']
        pts = np.array([[20.0, y, z] for y in np.linspace(-16, 16, 9) for z in (-3.0, 0.0, 3.0)])
        uv, _ = project(c['K'], c['T_camera_from_ego'], pts, c['D'])
        ref = np.array([self.metric.projection(p, c) for p in pts])
        np.testing.assert_allclose(uv, ref, atol=1e-9)


if __name__ == '__main__':
    unittest.main()
