import os
import tempfile
import unittest

from mot.submission import parse_prediction, read_submission, validate_submission, write_submission

SLIDE = '"[""a Car 12.5 0.4 -0.5 b Scooter 20 -2 -0.8""]"'


class SubmissionTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, 's.csv')

    def test_slide_example_parses(self):
        import csv
        import io
        row = next(csv.reader(io.StringIO('S01_00000,' + SLIDE)))
        objs = parse_prediction(row[1])
        self.assertEqual(objs[0], ('a', 'Car', 12.5, 0.4, -0.5))
        self.assertEqual(objs[1], ('b', 'Scooter', 20.0, -2.0, -0.8))

    def test_roundtrip_and_slide_quoting(self):
        frames = [('S01_00000', [('a', 'Car', 12.5, 0.4, -0.5), ('b', 'Scooter', 20, -2, -0.8)]),
                  ('S01_00001', [])]
        write_submission(self.path, frames)
        with open(self.path, encoding='utf-8') as f:
            text = f.read().splitlines()
        self.assertEqual(text[0], 'Id,PredictionString')
        self.assertEqual(text[2], 'S01_00001,"[""""]"')
        back = read_submission(self.path)
        self.assertEqual(back[0][1][0], ('a', 'Car', 12.5, 0.4, -0.5))
        self.assertEqual(back[1][1], [])
        self.assertEqual(validate_submission(self.path, ['S01_00000', 'S01_00001']), [])

    def test_validator_catches_errors(self):
        frames = [('S01_00000', [('1', 'Car', 1, 2, 3)]), ('S01_00001', [('1', 'Scooter', 1, 2, 3)])]
        write_submission(self.path, frames)
        errs = validate_submission(self.path, ['S01_00000', 'S01_00001', 'S01_00002'])
        self.assertTrue(any('changes class' in e for e in errs))
        self.assertTrue(any('missing' in e for e in errs))

    def test_same_id_in_other_sequence_is_independent(self):
        frames = [('S01_00000', [('1', 'Car', 1, 2, 3)]), ('S02_00000', [('1', 'Scooter', 1, 2, 3)])]
        write_submission(self.path, frames)
        self.assertEqual(validate_submission(self.path), [])

    def test_bad_strings(self):
        for bad in ('["a Car 1 2"]', '["a Truck 1 2 3"]', '["a", "b"]', '"a Car 1 2 3"', '["a Car 1 nan 3"]'):
            with self.assertRaises(ValueError):
                parse_prediction(bad)


if __name__ == '__main__':
    unittest.main()
