"""Tests for the three observation sources and their online behaviour."""
import unittest
from types import SimpleNamespace

import numpy as np

from mot.pipeline import variant
from mot.vision import descriptors, instance_sampler, reid_cost, supplement, update_descriptor, vision_kind


class VisionTest(unittest.TestCase):
    def test_independent_recipes(self):
        self.assertEqual([vision_kind(variant('t1_10' + k)) for k in 'mxyz'], [None, 'dino', 'mask', 'mask'])
        for name in ('fusion=4', 'instance_depth=-1', 'reid=2', 'reid=0.5', 'cues=height+instance_depth=0.5'):
            with self.assertRaises(ValueError):
                variant(name)

    def test_secondary_does_not_start_tracks_or_duplicate_primary(self):
        a = np.array([[0., 0., 10., 10., .1, 2.], [40., 0., 50., 10., .9, 3.]])
        b = np.array([[1., 0., 11., 10., .9, 2.], [20., 0., 30., 10., .95, 3.],
                      [40., 0., 50., 10., .99, 2.], [0., 20., 10., 30., .7, 2.]])
        c = supplement(a, b, .2, .5, 1)
        self.assertEqual(len(c), 3)
        self.assertEqual(a[0, 4], .1)
        np.testing.assert_allclose(c[:, 4], [.35, .9, .35])
        np.testing.assert_array_equal(c[1], a[1])
        self.assertEqual(supplement(a[:0], b[:0], .2, .5, 1).shape, (0, 6))

    def test_mask_uses_foreground_and_only_once(self):
        box = [0., 0., 10., 10.]
        obj = ('Car', .8, box, 2, False)
        mask = np.zeros((10, 10), dtype=bool)
        mask[:, :5] = True
        depth = np.where(mask, 10., 40.)
        bundle = dict(boxes=np.array([[*box, .91, 2]]), bits=np.packbits(mask))
        calib = SimpleNamespace(height=10, width=10)
        sample = instance_sampler(bundle, depth, calib, .5)
        self.assertEqual(list(sample([obj, obj]).values()), [10.])
        self.assertFalse(sample([('Scooter', *obj[1:])]))
        self.assertFalse(instance_sampler(bundle, depth, calib, .6)([obj]))
        self.assertFalse(sample([]))

    def test_appearance_never_relaxes_geometry_and_ignores_missing_features(self):
        track = SimpleNamespace(tsu=3, appearance=None)
        update_descriptor(track, np.array([1., 0.]))
        update_descriptor(track, np.array([0., 1.]))
        self.assertAlmostEqual(np.linalg.norm(track.appearance), 1.)
        c = np.array([[0., 1., np.inf]])
        reid_cost(c, [track], [np.array([0., 1.]), None, track.appearance], 'maha', .7)
        np.testing.assert_array_equal(c, [[np.inf, 1., np.inf]])
        track.tsu = 0
        c = np.zeros((1, 2))
        reid_cost(c, [track], [np.array([0., 1.]), track.appearance], 'iou', .7)
        self.assertLess(c[0, 1], c[0, 0])

    def test_descriptor_key_survives_lift_filtering(self):
        b = np.arange(8.).reshape(2, 4)
        lookup = descriptors(dict(boxes=b, emb=np.eye(2)))
        np.testing.assert_array_equal(lookup[tuple(b[1])], [0., 1.])
