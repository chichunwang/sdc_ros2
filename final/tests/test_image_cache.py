"""Single-image feature reuse must preserve every release without peeking ahead."""
import unittest
from types import SimpleNamespace

from mot.dataset import per_image_results


class ImageCacheTest(unittest.TestCase):
    def setUp(self):
        self.cal = object()
        self.calls = []

    def frame(self, i, sha, dup=False, seq='S01', cal=None):
        return SimpleNamespace(index=i, id=f'{seq}_{i:05d}', seq=seq, is_start=i == 0, image_path=(seq, i),
                               image_sha256=sha, duplicate=dup, calib=self.cal if cal is None else cal)

    def compute(self, path, _):
        self.calls.append(path)
        return len(self.calls)

    def test_consecutive_only_and_no_lookahead(self):
        frames = [self.frame(i, sha, dup) for i, (sha, dup) in
                  enumerate([('a', False), ('a', True), ('a', True), ('b', False), ('a', False)])]
        seen = []

        def read():
            for fr in frames:
                seen.append(fr.id)
                yield fr

        it = per_image_results(read(), self.compute)
        for i, expect in enumerate([1, 1, 1, 2, 3]):
            frame, value = next(it)
            self.assertEqual((frame.id, value), (frames[i].id, expect))
            self.assertEqual(len(seen), i+1)
        self.assertEqual(self.calls, [('S01', 0), ('S01', 3), ('S01', 4)])

    def test_never_reuse_across_sequence_gap_calibration_or_untrusted_hash(self):
        frames = [self.frame(2, 'a', True), self.frame(4, 'a', True), self.frame(5, 'a', True, cal=object()),
                  self.frame(6, 'a', True, 'S02'), self.frame(0, 'a', True, 'S03'), self.frame(1, 'b', True, 'S03'),
                  self.frame(2, '', True, 'S03'), self.frame(3, '', True, 'S03')]
        self.assertEqual([v for _, v in per_image_results(frames, self.compute)], list(range(1, 9)))

    def test_empty_source(self):
        self.assertEqual(list(per_image_results([], self.compute)), [])
        self.assertEqual(self.calls, [])


if __name__ == '__main__':
    unittest.main()
