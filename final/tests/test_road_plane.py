import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from mot.lift import CAR, LiftParams, depth_cues
from mot.road_plane import (RoadPlane, estimate_normal, marking_segments, rot_normal, two_family_normal)

ROOT = Path(__file__).resolve().parents[1]
K = np.array([[1040.18, 0.0, 720.04], [0.0, 1038.56, 464.34], [0.0, 0.0, 1.0]])
# camera_from_ego of the released Track01 calibration (rotation only matters here)
T_CAM_EGO = np.array(json.loads((ROOT / 'data/track01/dataset_track01/calibration/S02.json').read_text())
                     ['T_camera_from_ego']) if (ROOT / 'data/track01').exists() else None


def _calib():
    if T_CAM_EGO is not None:
        T = T_CAM_EGO
    else:
        T = np.eye(4)
        T[:3, :3] = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)   # x fwd, y left, z up -> camera
        T[:3, 3] = [0.08, -0.11, 0.08]
    return SimpleNamespace(K=K, D=np.zeros(5), T_cam_ego=T, width=1440, height=928)


def _render(n, d, with_box=True, thick_stop=False):
    """Dark road with white crosswalk stripes (and optionally a rectangular stop box) on the plane n . X = -d."""
    img = np.full((928, 1440, 3), 70, np.uint8)
    fwd = np.array([0, 0, 1.0]) - n[2] * n
    fwd /= np.linalg.norm(fwd)
    lat = np.cross(n, fwd)
    origin = -d * n

    def poly(pts):
        P = np.array([origin + a * fwd + b * lat for a, b in pts])
        uv = (K @ P.T).T
        uv = uv[:, :2] / uv[:, 2:]
        cv2.fillPoly(img, [np.round(uv * 4).astype(np.int32)], (235, 235, 235), lineType=cv2.LINE_AA, shift=2)

    for b in np.arange(-9.0, 9.01, 1.2):              # stripes 0.5 m wide, 3 m long, 12-15 m ahead
        poly([(12.0, b), (15.0, b), (15.0, b + 0.5), (12.0, b + 0.5)])
    if thick_stop:                                     # one 0.6 m stop line close to the camera (~50 px tall)
        poly([(3.2, -12.0), (3.8, -12.0), (3.8, 12.0), (3.2, 12.0)])
    if with_box:
        for a0 in (7.0, 10.5):                         # box lines across the lane, 0.25 m wide
            poly([(a0, -7.0), (a0 + 0.25, -7.0), (a0 + 0.25, 7.0), (a0, 7.0)])
        for b0 in (-7.0, 6.75):                        # box sides along the lane
            poly([(7.0, b0), (10.75, b0), (10.75, b0 + 0.25), (7.0, b0 + 0.25)])
    return img


class RoadPlaneTest(unittest.TestCase):
    def setUp(self):
        self.cal = _calib()
        self.n0 = self.cal.T_cam_ego[:3, :3] @ np.array([0, 0, 1.0])

    def test_recovers_known_tilt(self):
        n_true = rot_normal(self.n0, 0.4, -1.5)
        img = _render(n_true, 1.66)
        segs = marking_segments(img, self.n0, K)
        self.assertGreater(len(segs), 20)
        n_c, *_ = estimate_normal(segs, K, self.n0, 4.0)
        n, info = two_family_normal(segs, K, n_c)
        self.assertIsNotNone(n, info)
        err = np.degrees(np.arccos(np.clip(n @ n_true, -1, 1)))
        self.assertLess(err, 0.15, f'tilt error {err:.3f} deg')
        self.assertGreater(np.degrees(np.arccos(np.clip(self.n0 @ n_true, -1, 1))), 1.4)

    def test_one_family_is_rejected(self):
        img = _render(rot_normal(self.n0, 0.4, -1.5), 1.66, with_box=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'one_family.png'
            cv2.imwrite(str(path), img)
            rp = RoadPlane(n_frames=1)
            rp.push(path, self.cal)
        self.assertIsNone(rp.normal(), rp.info)

    def test_estimate_waits_for_n_frames_and_skips_duplicates(self):
        img = _render(rot_normal(self.n0, 0.3, -1.2), 1.66)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'two_family.png'
            cv2.imwrite(str(path), img)
            rp = RoadPlane(n_frames=3)
            rp.push(path, self.cal)
            rp.push(path, self.cal, duplicate=True)
            rp.push(path, self.cal)
            self.assertIsNone(rp.info)                  # only two distinct images so far
            rp.push(path, self.cal)
        self.assertEqual(rp.info['status'], 'used', rp.info)
        self.assertIsNotNone(rp.normal())

    def test_fallback_pass_keeps_a_thick_stop_line(self):
        n_true = rot_normal(self.n0, 0.3, -1.0)
        img = _render(n_true, 1.66, with_box=False, thick_stop=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'thick.png'
            cv2.imwrite(str(path), img)
            one = RoadPlane(n_frames=1)
            one.push(path, self.cal)
            two = RoadPlane(n_frames=1, fallback=(121, 0.985))
            two.push(path, self.cal)
        self.assertIsNone(one.normal(), one.info)
        self.assertIsNotNone(two.normal(), two.info)
        self.assertEqual(two.info['pass'], 1)
        err = np.degrees(np.arccos(np.clip(two.normal() @ n_true, -1, 1)))
        self.assertLess(err, 0.3, f'tilt error {err:.3f} deg')

    def test_assumed_normal_reproduces_ego_plane_cue(self):
        cal = self.cal
        p_off = LiftParams()
        p_on = LiftParams(ground_n=tuple(self.n0))
        for box in ([600, 400, 700, 520], [100, 430, 260, 500], [1100, 440, 1300, 610]):
            z_off = depth_cues(cal, CAR, box, np.nan, p_off)['ground']
            z_on = depth_cues(cal, CAR, box, np.nan, p_on)['ground']
            self.assertAlmostEqual(z_off, z_on, places=9)

    def test_default_is_off(self):
        self.assertIsNone(LiftParams().ground_n)


if __name__ == '__main__':
    unittest.main()
