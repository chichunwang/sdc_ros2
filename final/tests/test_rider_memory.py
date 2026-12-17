"""Controlled occlusions with known depth, order and rider identity."""
from types import SimpleNamespace as NS
import unittest

import numpy as np

from mot.pipeline import variant
from mot.rider_memory import Anchor, Profile, RiderMemory, anchors, unique
from mot.road_grid import RoadGrid
from mot.tracker import Track


class RiderTests(unittest.TestCase):
    def setUp(self):
        c = NS(width=1440, height=928, D=np.zeros(5),
               K=np.array([[1000., 0., 720.], [0., 1000., 464.], [0., 0., 1.]]),
               T_cam_ego=np.array([[0., -1., 0., 0.], [0., 0., -1., 0.],
                                   [1., 0., 0., 0.], [0., 0., 0., 1.]]))
        m = self.m = RiderMemory()
        m.fr = NS(index=4)
        m.grid, m.f = RoadGrid(c, [0, -1, 0], 1.8), 1000.
        m.labels = np.zeros((928, 1440), np.uint8)
        m.labels[500:580, 650:800] = 13
        m.front = [((650, 500, 800, 580), 12.)]
        tr = self.tr = Track(np.array([20., 0., -.9]), np.eye(3), 'Scooter', .9, 1.)
        tr.active, tr.out_id, tr.last_out, tr.tsu = True, '7', True, 2
        tr.age, tr.last_hit_age = 4, 2
        self.body = np.array([701., 488., 739., 554.])
        self.pose = np.array([[720., 473.], [720., 486.], [720., 496.]])
        self.colour = np.full((3, 3), 30.)
        sample = ((self.body-[720, 509]*2)/50, (self.pose-[720, 509])/50, .66, self.colour)
        m.profiles = {tr: Profile([sample]*3, False, 2)}
        m.people = [Anchor(self.pose+[5, 0], self.colour, 33, .95)]
        m.links, m.offsets = {}, {}

    def test_pose_adjusts_only_existing_report(self):
        before = self.tr.x.copy()
        self.assertEqual(self.m.associate([self.tr], [], [], np.eye(4)), [])
        np.testing.assert_allclose(self.m.offsets[self.tr], [0, -.05, 0], atol=1e-6)
        np.testing.assert_equal(self.tr.x, before)
        self.assertEqual(len(self.m.profiles[self.tr].samples), 3)

    def test_no_front_or_no_evidence(self):
        for case in ('behind', 'no_mask', 'ambiguous', 'unseen', 'old', 'colour', 'claimed', 'tentative', 'new'):
            with self.subTest(case=case):
                self.setUp()
                m = self.m
                if case == 'behind':
                    m.front = [((650, 500, 800, 580), 24.)]
                elif case == 'no_mask':
                    m.labels.fill(0)
                elif case == 'ambiguous':
                    m.people *= 2
                elif case == 'unseen':
                    m.people = []
                elif case == 'old':
                    self.tr.age = 11
                elif case == 'colour':
                    m.people[0].colour = self.colour+110
                elif case == 'claimed':
                    m.links[1] = 0
                elif case == 'tentative':
                    self.tr.active = False
                elif case == 'new':
                    m.profiles.clear()
                m.associate([self.tr], [], [], np.eye(4))
                self.assertEqual(m.offsets, {})

    def test_return_and_wrong_neighbour(self):
        m = self.m
        m.profiles[self.tr].blocked = True
        m.front = []
        m.links, m.bikes = {2: 0}, {2: self.body}
        m.meas = [None, None, NS(xyz=self.tr.x[:3])]
        self.assertEqual(m.associate([self.tr], [], [2], np.eye(4)), [(0, 0)])
        self.assertEqual(m.events[-1][0], 'rejoined')
        m.profiles[self.tr].blocked = True
        m.people[0] = Anchor(self.pose+[100, 0], self.colour+95, 33, .98)
        self.assertEqual(m.associate([self.tr], [(0, 0)], [2], np.eye(4)), [])
        self.assertEqual(m.events[-1][0], 'veto')

    def test_unique_two_way(self):
        self.assertEqual(list(unique([(0., 0, 1), (.1, 2, 1), (.8, 0, 0)])), [])
        self.assertEqual(list(unique([(.9, 0, 1), (.2, 1, 1)])), [(1, 1)])

    def test_cache_and_tiny_pose(self):
        fr = NS(id='x', image_sha256='a')
        k = np.tile([720., 470., 4.], (17, 1))
        k[5:7, 1], k[11:13, 1] = 477, 488
        p = dict(points=k, score=.91, box=[710, 465, 730, 500])
        caches = [dict(x=dict(sha256='a', people=v)) for v in [[], [p]]]
        img = np.zeros((928, 1440, 3), np.uint8)
        self.assertEqual(anchors(fr, caches, img, self.m.labels), [])
        self.assertFalse(anchors(fr, caches, img, self.m.labels, True)[0].visible)
        self.m.labels[:] = 12
        self.assertTrue(anchors(fr, caches, img, self.m.labels)[0].visible)
        k[5:7, 2] = -1
        self.assertEqual(anchors(fr, caches, img, self.m.labels), [])
        fr.image_sha256 = 'b'
        with self.assertRaises(ValueError):
            anchors(fr, caches, img, self.m.labels)

    def test_modes_are_opt_in(self):
        self.assertFalse(variant('t1_30e').rider_memory)
        self.assertEqual(variant('t1_33c').rider_memory, 'small')
        with self.assertRaises(ValueError):
            variant('rider_memory=occlusion')

